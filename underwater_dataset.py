import os

import torch
import torchvision
import random
from torch.utils.data import Dataset
import torch.nn.functional as F
from PIL import Image

import metrics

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


class Train_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root        # /home/wi/datasets/EUVP Dataset/Paired
        self.hr_path = []
        self.lr_path = []

        for folder in os.listdir(dataset_root):
            if folder == "underwater_scenes":
                continue
            lr_root = os.path.join(dataset_root, folder) + "/trainA"
            hr_root = os.path.join(dataset_root, folder) + "/trainB"
            self.hr_path = self.hr_path + get_paths_from_images(hr_root)
            self.lr_path = self.lr_path + get_paths_from_images(lr_root)

        self.dataset_len = len(self.hr_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        lr_img = Image.open(self.lr_path[item]).convert("RGB")

        file_name = os.path.basename(self.hr_path[item])
        file_name = os.path.splitext(file_name)[0]

        # 将原图与处理后的码图打包为一个列表送入处理，（转为tensor；归一化），返回一个列表
        [lr_img, hr_img] = transform_augment(
            [lr_img, hr_img], split="train", min_max=(-1, 1))
        return {'HR': hr_img, 'MOS': lr_img}, file_name


class Valid_Dataset(Dataset):
    def __init__(self, dataset_root, valid_num=-1):
        self.dataset_root = dataset_root        # /home/wi/datasets/EUVP Dataset/test_samples
        hr_root = dataset_root + "/GTr"
        lr_root = dataset_root + "/Inp"

        self.hr_path = get_paths_from_images(hr_root)
        self.lr_path = get_paths_from_images(lr_root)
        self.dataset_len = len(self.lr_path)
        self.valid_num = valid_num

    def __len__(self):
        if self.valid_num == -1:
            return self.dataset_len
        else:
            return self.valid_num + 1

    def __getitem__(self, item):
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        lr_img = Image.open(self.lr_path[item]).convert("RGB")

        file_name = os.path.basename(self.lr_path[item])
        file_name = os.path.splitext(file_name)[0]

        min_max = (-1, 1)
        hr_img = torchvision.transforms.ToTensor()(hr_img)
        hr_img = hr_img * (min_max[1] - min_max[0]) + min_max[0]        
        lr_img = torchvision.transforms.ToTensor()(lr_img)
        lr_img = lr_img * (min_max[1] - min_max[0]) + min_max[0]
        return {"HR": hr_img, "LR": lr_img}, file_name
    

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
        return {'HR': hr_img, 'MOS': lr_img}, file_name


class Valid_uieb_Dataset(Dataset):
    def __init__(self, dataset_root, valid_num=-1):
        self.dataset_root = dataset_root    
        # lr_root = os.path.join(dataset_root, "lr-768")
        # hr_root = os.path.join(dataset_root, "gt-768")

        self.lr_path = get_paths_from_images(dataset_root)
        # self.hr_path = get_paths_from_images(hr_root)
        self.dataset_len = len(self.lr_path)
        self.valid_num = valid_num

    def __len__(self):
        if self.valid_num == -1:
            return self.dataset_len
        else:
            return self.valid_num + 1

    def __getitem__(self, item):
        img_multiple_of = 4
        lr_img = Image.open(self.lr_path[item]).convert("RGB")
        # hr_img = Image.open(self.hr_path[item]).convert("RGB")

        file_name = os.path.basename(self.lr_path[item])
        file_name = os.path.splitext(file_name)[0]

        min_max = (-1, 1)     
        lr_img = torchvision.transforms.ToTensor()(lr_img)

        # Pad the input if not_multiple_of 8
        height,width = lr_img.shape[1], lr_img.shape[2]
        H,W = ((height+img_multiple_of)//img_multiple_of)*img_multiple_of, ((width+img_multiple_of)//img_multiple_of)*img_multiple_of
        padh = H-height if height%img_multiple_of!=0 else 0
        padw = W-width if width%img_multiple_of!=0 else 0
        lr_img = F.pad(lr_img, (0,padw,0,padh), 'reflect')

        lr_img = lr_img * (min_max[1] - min_max[0]) + min_max[0]
        # hr_img = torchvision.transforms.ToTensor()(hr_img)
        # hr_img = hr_img * (min_max[1] - min_max[0]) + min_max[0]
        return lr_img, file_name, height, width
    

class Train_Gan_Dataset(Dataset):
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root        # /home/wi/datasets/EUVP Dataset/Paired
        self.hr_path = []
        self.lr_path = []

        lr_root = os.path.join(dataset_root, "256_fake")
        hr_root = os.path.join(dataset_root, "256_GT") 
        self.hr_path = self.hr_path + get_paths_from_images(hr_root)
        self.lr_path = self.lr_path + get_paths_from_images(lr_root)

        self.dataset_len = len(self.hr_path)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, item):
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        lr_img = Image.open(self.lr_path[item]).convert("RGB")

        file_name = os.path.basename(self.hr_path[item])
        file_name = os.path.splitext(file_name)[0]

        # 将原图与处理后的码图打包为一个列表送入处理，（转为tensor；归一化），返回一个列表
        [lr_img, hr_img] = transform_augment(
            [lr_img, hr_img], split="train", min_max=(-1, 1))
        return {'HR': hr_img, 'MOS': lr_img}, file_name
    
    def check_path_list(self):
        print(self.hr_path[:20])
        print(self.lr_path[:20])
    

class Valid_Gan_Dataset(Dataset):
    def __init__(self, dataset_root, valid_num=-1):
        self.dataset_root = dataset_root        # /home/wi/datasets/EUVP Dataset/test_samples
        hr_root = dataset_root + "/GT"
        lr_root = dataset_root + "/256_fake"

        self.hr_path = get_paths_from_images(hr_root)
        self.lr_path = get_paths_from_images(lr_root)
        self.dataset_len = len(self.lr_path)
        self.valid_num = valid_num

    def __len__(self):
        if self.valid_num == -1:
            return self.dataset_len
        else:
            return self.valid_num + 1

    def __getitem__(self, item):
        hr_img = Image.open(self.hr_path[item]).convert("RGB")
        lr_img = Image.open(self.lr_path[item]).convert("RGB")

        file_name = os.path.basename(self.lr_path[item])
        file_name = os.path.splitext(file_name)[0]

        min_max = (-1, 1)
        hr_img = torchvision.transforms.ToTensor()(hr_img)
        hr_img = hr_img * (min_max[1] - min_max[0]) + min_max[0]        
        lr_img = torchvision.transforms.ToTensor()(lr_img)
        lr_img = lr_img * (min_max[1] - min_max[0]) + min_max[0]
        return {"HR": hr_img, "LR": lr_img}, file_name
    
    def check_path_list(self):
        print(self.hr_path[:20])
        print(self.lr_path[:20])
    

if __name__ == "__main__":
    dataset_root = "/home/wi/datasets/crop_UIEB"
    dataset = Train_uieb_Dataset(dataset_root)
    img_dict, _ = dataset.__getitem__(3000)
    hr_img = metrics.tensor2img(img_dict["HR"])
    mos_img = metrics.tensor2img(img_dict["MOS"])
    # 保存图片
    metrics.save_img(hr_img, "hr_img.jpg")
    metrics.save_img(mos_img, "mos_img.jpg")
