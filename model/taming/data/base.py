import bisect
import numpy as np
import albumentations
from PIL import Image
import io
from read_cache_op_py import read_cache_op_py
import torch
from torch.utils.data import Dataset, ConcatDataset
import torchvision.transforms.functional as TF
import PIL
import niofs


access_key = "b243cd44292b6ae9"
secret_key = "502bc2ecd51649ab81bbcd5d7d03c618"
client = niofs.Client(access_key, secret_key)


class ConcatDatasetWithIndex(ConcatDataset):
    """Modified from original pytorch code to return dataset idx"""

    def __getitem__(self, idx):
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx], dataset_idx


class ImagePaths(Dataset):
    def __init__(self, paths, size=None, random_crop=False, labels=None):
        self.size = size
        self.random_crop = random_crop

        self.labels = dict() if labels is None else labels
        self.labels["file_path_"] = paths
        self._length = len(paths)

        if self.size is not None and self.size > 0:
            if not self.random_crop:
                self.rescaler = albumentations.SmallestMaxSize(max_size=self.size)
                self.cropper = albumentations.CenterCrop(
                    height=self.size, width=self.size
                )

                self.preprocessor = albumentations.Compose([self.rescaler, self.cropper])
            else:
                self.preprocessor = albumentations.RandomResizedCrop(
                    height=self.size, width=self.size, scale=(0.2, 1.0)
                )
        else:
            self.preprocessor = lambda **kwargs: kwargs

    def __len__(self):
        return self._length

    def preprocess_image(self, image_path):
        image = Image.open(image_path)
        if not image.mode == "RGB":
            image = image.convert("RGB")

        image.load()
        image = np.asarray(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image / 127.5 - 1.0).astype(np.float32)
        return image

    def __getitem__(self, i):
        example = dict()
        example["image"] = self.preprocess_image(self.labels["file_path_"][i])
        for k in self.labels:
            example[k] = self.labels[k][i]
        return example


def check_data(_path):
    path = _path.split(":")[1] if ":" in _path else _path
    path = path[1:] if path[0] == '/' else path
    bucket = path.split("/")[0]
    if " " in path:
        byts = path.split(" ")[1]
        path = path.split(" ")[0]
    else:
        byts = 0

    key = "/".join(path.split("/")[1:])

    try:
        true_byts = client.head_object(bucket, Key=key)["ContentLength"]
        # obj may not exist, it will raise an error
    except:
        # print(f"[not exist]{_path} does not exist!", flush=True)
        true_byts = byts

    return "/" + path + " " + str(true_byts)


CAM_LIST = ["fw","fl","fn","fr","rl","rn","rr",]

class CephPaths(ImagePaths):
    def __init__(self, paths, size=None, random_crop=False, labels=None, sample_cam=True, sample_ratio=[0.7, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]):
        super().__init__(paths, size, random_crop, labels)
        self.sample_cam = sample_cam
        self.sample_ratio = sample_ratio

    def preprocess_image(self, image_path):
        image_path = check_data(image_path)
        item = read_cache_op_py([image_path])[0]
        item = torch.load(io.BytesIO(item))
        cam = "FW"

        cam_sampled = np.random.choice(CAM_LIST, p=self.sample_ratio)
        if self.sample_cam and cam_sampled in item["frame_data"]:
            cam = cam_sampled

        fpath = (
            item["output_surfix"]
            + "/"
            + item["frame_data"][cam]["undistorted_ceph_path"]
        )
        fpath = "/" + fpath.split(":")[1]
        fpath = fpath.replace("s3:", "/")
        fpath = check_data(fpath)

        image = read_cache_op_py([fpath])[0]
        image = Image.open(io.BytesIO(image))

        if cam not in ['FN', 'RN']:
            s = [1080, 1920]# [1152, 2048]

            # 192, 352
            image = TF.resize(image, s, interpolation=TF.InterpolationMode.BICUBIC)
            image = TF.crop(image, 324, 480, 432, 960)

        else:
            image =TF.resize(image, [432, 960], interpolation=TF.InterpolationMode.BICUBIC)

        if not image.mode == "RGB":
            image = image.convert("RGB")

        image.load()
        image = np.asarray(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image / 127.5 - 1.0).astype(np.float32)
        return image
    

class CephImagePaths(ImagePaths):
    def preprocess_image(self, image_path):
        fpath = image_path
        fpath = check_data(fpath)

        image = read_cache_op_py([fpath])[0]
        image = Image.open(io.BytesIO(image))

        if not image.mode == "RGB":
            image = image.convert("RGB")

        image.load()
        image = np.asarray(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image / 127.5 - 1.0).astype(np.float32)
        return image


class NumpyPaths(ImagePaths):
    def preprocess_image(self, image_path):
        image = np.load(image_path).squeeze(0)  # 3 x 1024 x 1024
        image = np.transpose(image, (1, 2, 0))
        image = Image.fromarray(image, mode="RGB")
        image = np.array(image).astype(np.uint8)
        image = self.preprocessor(image=image)["image"]
        image = (image / 127.5 - 1.0).astype(np.float32)
        return image
