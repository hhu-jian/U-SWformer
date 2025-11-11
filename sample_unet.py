import os
import sys

import torch
import torchvision
from tqdm import tqdm

from collections import OrderedDict

import metrics
from underwater_dataset import Valid_uieb_Dataset
# from original_unet import create_sr256_unet
from simple_unet import create_sr256_unet


def main():
    valid_dataset_root = r"E:\ssd\ssd\chinamm2019uw\chinamm2019uw_train\JPEGImages"
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    valid_dataset = Valid_uieb_Dataset(valid_dataset_root, valid_num=-1)
    valid_dataloader = torch.utils.data.DataLoader(dataset=valid_dataset,
                                                   batch_size=1,
                                                   shuffle=False,
                                                   num_workers=4)

    # 初始化模型与优化器
    model = create_sr256_unet(in_channel=3, inner_channel=64, channel_mults=(1, 2, 4, 4)).cuda()
    state_dict = torch.load("U-SWformer(lab5e8)")
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=True)

    valid_dataloader = tqdm(valid_dataloader, file=sys.stdout)
    model.eval()
    for lr_img, filename, height, width in valid_dataloader:
        with torch.no_grad():
            lr_img = lr_img.cuda()
            rebuild_img = model(lr_img)
            rebuild_img = rebuild_img[:,:,:height,:width]
            # torchvision.utils.save_image(rebuild_img, "/home/wi/mosaic-breaker/vqgan/samole_underwater/" + filename[0] + ".jpg") 
            rebuild_img = rebuild_img.detach().float().cpu()
            rebuild_img = metrics.tensor2img(rebuild_img)
            # 保存图片
            metrics.save_img(rebuild_img,  r"E:\ssd\ssd\enhanced_imgs\\" + filename[0] + ".jpg")


if __name__ == "__main__":
    main()
