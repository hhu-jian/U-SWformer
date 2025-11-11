import os
import sys
import argparse
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import utils as vutils
from torch.cuda.amp import autocast, GradScaler
from torch.autograd import Variable
from collections import OrderedDict

# 导入分布式训练所需模块
import torch.distributed as dist
import torch.multiprocessing as mp

from lpips import LPIPS
from dataset import Build_Dataset, Train_uieb_Dataset
from discriminator import Discriminator
from utils import weights_init
from simple_unet import create_sr256_unet
from loss.LAB import lab_Loss


def set_device(x):
    if isinstance(x, dict):
        for key, item in x.items():
            if item is not None:
                x[key] = item.cuda()

    elif isinstance(x, list):
        for item in x:
            if item is not None:
                item = item.cuda()

    else:
        x = x.cuda()
    return x


def get_ddp_generator(seed=3407):
    local_rank = dist.get_rank()
    g = torch.Generator()
    g.manual_seed(seed + local_rank)
    return g


def init_ddp(local_rank):
    torch.cuda.set_device(local_rank)
    os.environ['RANK'] = str(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')


def is_dist_avail_and_initialized():
    """检查是否支持分布式环境"""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def main(local_rank, args):
    init_ddp(local_rank)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # train_dataset = Build_Dataset(args.dataset_path)
    train_dataset = Train_uieb_Dataset(dataset_root="/home/wi/datasets/crop_UIEB")
    g = get_ddp_generator()
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                   batch_size=args.batch_size,
                                                   shuffle=False,
                                                   drop_last=True,
                                                   num_workers=4,
                                                   pin_memory=True,
                                                   sampler=train_sampler,
                                                   generator=g)
    
    model = create_sr256_unet(in_channel=3, inner_channel=64, channel_mults=(1, 2, 4, 4), dropout=0.0).cuda()
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)       # , find_unused_parameters=True
    discriminator = Discriminator(args).cuda()
    discriminator.apply(weights_init)
    discriminator = torch.nn.parallel.DistributedDataParallel(discriminator, device_ids=[local_rank])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(discriminator)
    # 感知损失 
    perceptual_loss = LPIPS().eval().cuda()

    # 恢复训练
    if args.epoch_restore != 1:
        weights_dir = "/home/wi/mosaic-breaker/vqgan/stage1_weights/unet/epoch" + str(args.epoch_restore)
        checkpoint = torch.load(weights_dir, map_location="cpu")
        model.load_state_dict(checkpoint, strict=True)

        weights_dir = "/home/wi/mosaic-breaker/vqgan/stage1_weights/discriminator/epoch" + str(args.epoch_restore)
        checkpoint = torch.load(weights_dir, map_location="cpu")
        discriminator.load_state_dict(checkpoint, strict=True)

    opt_vq = torch.optim.Adam(model.parameters(),
        lr=args.learning_rate / 2, eps=1e-08, betas=(args.beta1, args.beta2))
    opt_disc = torch.optim.Adam(discriminator.parameters(),
                                lr=args.learning_rate / 2, eps=1e-08, betas=(args.beta1, args.beta2))
    lab_func = lab_Loss().cuda()
    scaler = GradScaler()

    # 开始训练
    steps_per_epoch = 2 * len(train_dataloader)
    for epoch in range(args.epoch_restore, args.epochs + 1):
        # 刷新统计信息字典
        running_results = {"vq_loss": 0, "gan_loss": 0}

        train_sampler.set_epoch(epoch)
        
        model.train()
        discriminator.train()
        
        opt_vq.zero_grad()
        opt_disc.zero_grad()

        # 在进程0中打印训练进度
        if is_main_process():
            train_dataloader = tqdm(train_dataloader, file=sys.stdout)

        for i, zip in enumerate(train_dataloader):
            with autocast(dtype=torch.float16):
                hr_imgs = zip[0]["HR"].cuda()
                lr_imgs = zip[0]["LR"].cuda()
                rebuild_imgs = model(lr_imgs)

                # disc_real = discriminator(imgs)
                disc_fake = discriminator(rebuild_imgs)

                disc_factor = model.module.adopt_weight(args.disc_factor, epoch*steps_per_epoch+i, threshold=args.disc_start)
                per_loss = perceptual_loss(hr_imgs, rebuild_imgs)       # 计算感知损失
                rec_loss = torch.abs(hr_imgs - rebuild_imgs)                   # 计算L1损失
                perceptual_rec_loss = args.perceptual_loss_factor * per_loss + args.rec_loss_factor * rec_loss
                perceptual_rec_mean_loss = perceptual_rec_loss.mean()
                g_loss = -torch.mean(disc_fake)                             # 计算生成损失
                lab_loss = 0.00000005 * lab_func(rebuild_imgs.add(1).mul(0.5), hr_imgs.add(1).mul(0.5))  

                λ = model.module.calculate_lambda(perceptual_rec_mean_loss, g_loss)
                vq_loss = perceptual_rec_mean_loss + disc_factor * λ * g_loss + lab_loss 

                opt_vq.zero_grad()  
                scaler.scale(vq_loss).backward()  
                scaler.step(opt_vq)            
                # vq_loss.backward()
                # opt_vq.step()

                disc_real = discriminator(hr_imgs)
                disc_fake = discriminator(rebuild_imgs.detach())
                d_loss_real = torch.mean(F.relu(1. - disc_real))
                d_loss_fake = torch.mean(F.relu(1. + disc_fake))
                gan_loss = 0.5 * disc_factor * (d_loss_real + d_loss_fake)

                # 更新权重          
                opt_disc.zero_grad()
                scaler.scale(gan_loss).backward()  
                scaler.step(opt_disc)      
                # gan_loss.backward(retain_graph=True)                
                # opt_disc.step()
                scaler.update()

            # 更新统计信息
            running_results['vq_loss'] += vq_loss.item()
            running_results['gan_loss'] += gan_loss.item()
            # 在进程0中打印训练信息，保存训练图像
            if is_main_process():
                train_dataloader.desc = "[epoch %d/%d] vq_loss: %.4f, gan_loss: %.4f" % (epoch, args.epochs, running_results["vq_loss"] / (i + 1),
                                                                                            running_results["gan_loss"] / (i + 1))  
                if i % 500 == 0:
                    with torch.no_grad():
                        real_fake_images = torch.cat((hr_imgs.add(1).mul(0.5)[:4], rebuild_imgs.add(1).mul(0.5)[:4]))
                        vutils.save_image(real_fake_images, os.path.join("/home/wi/mosaic-breaker/vqgan/results", f"{epoch}_{i}.jpg"), nrow=4) 

        # 等待所有进程计算完毕
        if "cuda" != torch.device("cpu"):
            torch.cuda.synchronize("cuda")

        # 保存权重(在主进程上)
        if epoch % 10 == 0:
            if is_main_process():
                torch.save(model.state_dict(), args.weights_dir + "/unet/epoch{}".format(epoch))
                torch.save(discriminator.state_dict(), args.weights_dir + "/discriminator/epoch{}".format(epoch))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VQGAN")
    parser.add_argument('--latent-dim', type=int, default=256, help='Latent dimension n_z (default: 256)')
    parser.add_argument('--image-size', type=int, default=256, help='Image height and width (default: 256)')
    parser.add_argument('--num-codebook-vectors', type=int, default=1024, help='Number of codebook vectors (default: 256)')
    parser.add_argument('--beta', type=float, default=0.25, help='Commitment loss scalar (default: 0.25)')
    parser.add_argument('--image-channels', type=int, default=3, help='Number of channels of images (default: 3)')
    parser.add_argument('--dataset-path', type=str, default='/data', help='Path to data (default: /data)')
    parser.add_argument('--device', type=str, default="cuda", help='Which device the training is on')
    parser.add_argument('--batch-size', type=int, default=6, help='Input batch size for training (default: 6)')
    parser.add_argument('--epochs', type=int, default=400, help='Number of epochs to train (default: 50)')
    parser.add_argument('--learning-rate', type=float, default=3e-05, help='Learning rate (default: 0.0002)')    # 2.25e-05
    parser.add_argument('--beta1', type=float, default=0.5, help='Adam beta param (default: 0.0)')
    parser.add_argument('--beta2', type=float, default=0.9, help='Adam beta param (default: 0.999)')
    parser.add_argument('--disc-start', type=int, default=10000, help='When to start the discriminator (default: 0)')   #default: 10000
    parser.add_argument('--disc-factor', type=float, default=1., help='')
    parser.add_argument('--rec-loss-factor', type=float, default=1., help='Weighting factor for reconstruction loss.')
    parser.add_argument('--perceptual-loss-factor', type=float, default=1., help='Weighting factor for perceptual loss.')

    parser.add_argument('--epoch_restore', type=int, default=1)
    parser.add_argument('--weights_dir', type=str, default="/home/wi/mosaic-breaker/vqgan/stage1_weights")
    parser.add_argument("--gpu", default='0,1')

    args = parser.parse_args()
    args.dataset_path = r"/home/wi/yolov5-master/diffusion_dataset/train/hr"

    # 以下几行用于启动多进程DDP
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '19198'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    world_size = torch.cuda.device_count()
    os.environ['WORLD_SIZE'] = str(world_size)

    mp.spawn(main, args=(args, ), nprocs=torch.cuda.device_count())

