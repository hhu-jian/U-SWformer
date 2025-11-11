import os
import random

import torch
import torchvision
from torch.utils.data import Dataset
from PIL import Image


IMG_EXTENSIONS = ['.jpg', '.JPG', '.jpeg', '.JPEG',
                  '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP']


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def get_paths_from_images(path):
    """
    这段代码的目的是从指定目录中查找所有的图像文件，并返回一个按文件名排序的列表，
    如果目录不存在或者没有找到有效的图像文件，则会抛出相关的错误信息。
    """
    assert os.path.isdir(path), '{:s} is not a valid directory'.format(path)
    images = []
    for dirpath, _, fnames in sorted(os.walk(path)):
        for fname in sorted(fnames):
            if is_image_file(fname):
                img_path = os.path.join(dirpath, fname)
                images.append(img_path)
    assert images, '{:s} has no valid image file'.format(path)
    return sorted(images)


# totensor = torchvision.transforms.ToTensor()
# hflip = torchvision.transforms.RandomHorizontalFlip()
def transform_augment(img_list, split='val', min_max=(-1, 1)):
    imgs = [torchvision.transforms.ToTensor()(img) for img in img_list]
    if split == 'train':
        imgs = torch.stack(imgs, 0)
        imgs = torchvision.transforms.RandomHorizontalFlip()(imgs)
        imgs = torch.unbind(imgs, dim=0)
    ret_img = [img * (min_max[1] - min_max[0]) + min_max[0] for img in imgs]
    return ret_img


class Build_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root
        self.imgs_path = get_paths_from_images(dataset_root)
        self.dataset_len = len(self.imgs_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        imgs = Image.open(self.imgs_path[item]).convert("RGB")

        file_name = os.path.basename(self.imgs_path[item])
        file_name = os.path.splitext(file_name)[0]

        min_max = (-1, 1)
        imgs = torchvision.transforms.ToTensor()(imgs)
        imgs = imgs * (min_max[1] - min_max[0]) + min_max[0]
        return imgs, file_name
    

class Transformer_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root 
        self.mos_path = dataset_root + "/mask_mosaic"
        self.hrzq_root = dataset_root + "/hr_zq"
        self.imgs_path = get_paths_from_images(self.mos_path)
        self.dataset_len = len(self.imgs_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        imgs = Image.open(self.imgs_path[item]).convert("RGB")

        file_name = os.path.basename(self.imgs_path[item])
        file_name = os.path.splitext(file_name)[0]

        zq_path = self.hrzq_root + "/" + file_name + ".pt"
        label_path = self.hrzq_root + "/" + file_name + "_label.pt"
        zq = torch.load(zq_path, map_location="cpu")
        zq = zq.squeeze()
        label = torch.load(label_path, map_location="cpu")

        min_max = (-1, 1)
        imgs = torchvision.transforms.ToTensor()(imgs)
        imgs = imgs * (min_max[1] - min_max[0]) + min_max[0]
        return imgs, zq, label
    

class Train_uieb_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root        # /home/wi/datasets/UIEB
        self.hr_path = []
        self.lr_path = []
        lr_root = os.path.join(dataset_root, "crop_raw")
        hr_root = os.path.join(dataset_root, "crop_reference")
        self.hr_path = self.hr_path + get_paths_from_images(hr_root)
        self.lr_path = self.lr_path + get_paths_from_images(lr_root)

        self.dataset_len = len(self.hr_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        lr_img = Image.open(self.lr_path[item]).convert("RGB")

        # h, w = hr_img.height, hr_img.width
        # if h < 256 or w < 256:
        #     hr_img = hr_img.resize((256, 256))
        #     lr_img = lr_img.resize((256, 256))

        # h, w = hr_img.height, hr_img.width
        # h_random_num = random.randint(0, h - 256)
        # w_random_num = random.randint(0, w - 256)
        # hr_img = hr_img.crop((w_random_num, h_random_num, w_random_num + 256, h_random_num + 256))
        # lr_img = lr_img.crop((w_random_num, h_random_num, w_random_num + 256, h_random_num + 256))

        file_name = os.path.basename(self.hr_path[item])
        file_name = os.path.splitext(file_name)[0]

        # 将原图与处理后的码图打包为一个列表送入处理，（转为tensor；归一化），返回一个列表
        [lr_img, hr_img] = transform_augment(
            [lr_img, hr_img], split="train", min_max=(-1, 1))
        return {'HR': hr_img, 'LR': lr_img}, file_name
    

class Train_mos_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root
        hr_root = dataset_root + "/hr"
        mos_root = dataset_root + "/rand_mosaic"
        vq_root = dataset_root + "/vq_mosaic"
        self.label_root = dataset_root + "/label"
        self.hr_path = get_paths_from_images(hr_root)
        self.mos_path = get_paths_from_images(mos_root)
        self.vq_path = get_paths_from_images(vq_root)
        self.dataset_len = len(self.hr_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        """
        读入高清图与码图，并在马赛克区域随机掩玛
        """
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        mos_img = Image.open(self.mos_path[item]).convert("RGB")
        vq_img = Image.open(self.vq_path[item]).convert("RGB")

        file_name = os.path.basename(self.hr_path[item])
        file_name = os.path.splitext(file_name)[0]

        ###
        txt_path = self.dataset_root + "/label/" + file_name + ".txt"
        wh_list = []
        with open(txt_path, "r") as file:
            file_content = file.read().split(",")
            for item in file_content:
                wh_list.append(item.strip())
        w, h = int(wh_list[0]), int(wh_list[1])

        top_left_x = 127 - (w // 2 + 1)
        top_left_y = 127 - (h // 2 + 1)
        region = (top_left_x, top_left_y, top_left_x + w, top_left_y + h)
        selected_region = vq_img.crop(region)
        mos_img.paste(selected_region, region)
        ###

        # 将原图与处理后的码图打包为一个列表送入处理，（转为tensor；归一化），返回一个列表
        [mos_img, hr_img] = transform_augment(
            [mos_img, hr_img], split="train", min_max=(-1, 1))
        return {'HR': hr_img, 'LR': mos_img}, file_name
    

class Valid_mos_Dataset(Dataset):
    def __init__(self, dataset_root, valid_num=-1):
        self.dataset_root = dataset_root
        # mos_root = dataset_root + "/rand_mosaic"
        mos_root = dataset_root + "/mosaic"
        vq_root = dataset_root + "/vq_mosaic"
        self.label_root = dataset_root + "/label"
        self.mos_path = get_paths_from_images(mos_root)
        self.vq_path = get_paths_from_images(vq_root)
        self.dataset_len = len(self.mos_path)
        self.valid_num = valid_num

    def __len__(self):
        if self.valid_num == -1:
            return self.dataset_len
        else:
            return self.valid_num + 1

    def __getitem__(self, item):
        """
        读入高清图与码图，并在马赛克区域随机掩玛
        """
        mos_img = Image.open(self.mos_path[item]).convert("RGB")
        vq_img = Image.open(self.vq_path[item]).convert("RGB")

        ###
        file_name = os.path.basename(self.mos_path[item])
        file_name = os.path.splitext(file_name)[0]
        txt_path = self.dataset_root + "/label/" + file_name + ".txt"
        wh_list = []
        with open(txt_path, "r") as file:
            file_content = file.read().split(",")
            for item in file_content:
                wh_list.append(item.strip())
        w, h = int(wh_list[0]), int(wh_list[1])

        top_left_x = 127 - (w // 2 + 1)
        top_left_y = 127 - (h // 2 + 1)
        region = (top_left_x, top_left_y, top_left_x + w, top_left_y + h)
        selected_region = vq_img.crop(region)
        mos_img.paste(selected_region, region)
        ###

        min_max = (-1, 1)
        mos_img = torchvision.transforms.ToTensor()(mos_img)
        mos_img = mos_img * (min_max[1] - min_max[0]) + min_max[0]
        return mos_img, file_name
    

if __name__ == "__main__":
    dataset_root = "/home/wi/yolov5-master/diffusion_dataset/train"
    dataset = Transformer_Dataset(dataset_root)
    img, zq, label = dataset.__getitem__(500)
    print(img.shape)
    print(zq.shape)
    print(label.shape)
