from typing import Mapping
import os
import re
import torch
import numpy as np

import functools
import tensorflow_datasets as tfds
import tensorflow as tf
import torch.distributed
from .point_tracking_dataset import add_tracks


def _configure_tensorflow_memory() -> None:
    """Limit TensorFlow GPU preallocation to avoid starving PyTorch."""
    if os.getenv("RETRACKER_TF_DISABLE_GPU", "0") == "1":
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        return

    if os.getenv("RETRACKER_TF_ALLOW_GROWTH", "1") != "1":
        return

    try:
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


_configure_tensorflow_memory()


def default_color_augmentation_fn(
        inputs: Mapping[str, tf.Tensor]) -> Mapping[str, tf.Tensor]:
    """Standard color augmentation for videos.

    Args:
        inputs: A DatasetElement containing the item 'video' which will have
        augmentations applied to it.

    Returns:
        A DatasetElement with all the same data as the original, except that
        the video has augmentations applied.
    """
    zero_centering_image = True
    prob_color_augment = 0.8
    prob_color_drop = 0.2

    frames = inputs['video']
    if frames.dtype != tf.float32:
        raise ValueError('`frames` should be in float32.')

    def color_augment(video: tf.Tensor) -> tf.Tensor:
        """Do standard color augmentations."""
        # Note the same augmentation will be applied to all frames of the video.
        if zero_centering_image:
            video = 0.5 * (video + 1.0)
        video = tf.image.random_brightness(video, max_delta=32. / 255.)
        video = tf.image.random_saturation(video, lower=0.6, upper=1.4)
        video = tf.image.random_contrast(video, lower=0.6, upper=1.4)
        video = tf.image.random_hue(video, max_delta=0.2)
        video = tf.clip_by_value(video, 0.0, 1.0)
        if zero_centering_image:
            video = 2 * (video-0.5)
        return video

    def color_drop(video: tf.Tensor) -> tf.Tensor:
        video = tf.image.rgb_to_grayscale(video)
        video = tf.tile(video, [1, 1, 1, 1, 3])
        return video

    # Eventually applies color augmentation.
    coin_toss_color_augment = tf.random.uniform(
        [], minval=0, maxval=1, dtype=tf.float32)
    frames = tf.cond(
        pred=tf.less(coin_toss_color_augment,
                    tf.cast(prob_color_augment, tf.float32)),
        true_fn=lambda: color_augment(frames),
        false_fn=lambda: frames)

    # Eventually applies color drop.
    coin_toss_color_drop = tf.random.uniform(
        [], minval=0, maxval=1, dtype=tf.float32)
    frames = tf.cond(
        pred=tf.less(coin_toss_color_drop, tf.cast(prob_color_drop, tf.float32)),
        true_fn=lambda: color_drop(frames),
        false_fn=lambda: frames)
    result = {**inputs}
    result['video'] = frames

    return result


def add_default_data_augmentation(ds: tf.data.Dataset) -> tf.data.Dataset:
    return ds.map(
        default_color_augmentation_fn, num_parallel_calls=tf.data.AUTOTUNE)


def create_point_tracking_dataset(
    data_dir=None,
    color_augmentation=True,
    train_size=(256, 256),
    shuffle_buffer_size=1,
    split='train',
    # batch_dims=tuple(),
    batch_size=1,
    repeat=True,
    vflip=False,
    random_crop=True,
    tracks_to_sample=2000,
    sampling_stride=4,
    max_seg_id=40,
    max_sampled_frac=0.8,
    num_parallel_point_extraction_calls=1,
    subset='train[:0.01%]',
    **kwargs):
    """Construct a dataset for point tracking using Kubric.

    Args:
        train_size: Tuple of 2 ints. Cropped output will be at this resolution
        shuffle_buffer_size: Int. Size of the shuffle buffer
        split: Which split to construct from Kubric.  Can be 'train' or
        'validation'.
        batch_dims: Sequence of ints. Add multiple examples into a batch of this
        shape.
        repeat: Bool. whether to repeat the dataset.
        vflip: Bool. whether to vertically flip the dataset to test generalization.
        random_crop: Bool. whether to randomly crop videos
        tracks_to_sample: Int. Total number of tracks to sample per video.
        sampling_stride: Int. For efficiency, query points are sampled from a
        random grid of this stride.
        max_seg_id: Int. The maxium segment id in the video.  Note the size of
        the to graph is proportional to this number, so prefer small values.
        max_sampled_frac: Float. The maximum fraction of points to sample from each
        object, out of all points that lie on the sampling grid.
        num_parallel_point_extraction_calls: Int. The num_parallel_calls for the
        map function for point extraction.
        snap_to_occluder: If true, query points within 1 pixel of occlusion 
        boundaries will track the occluding surface rather than the background.
        This results in models which are biased to track foreground objects
        instead of background.  Whether this is desirable depends on downstream
        applications.
        **kwargs: additional args to pass to tfds.load.

    Returns:
        The dataset generator.
    """
    ds = tfds.load(
        'panning_movi_e/256x256',
        data_dir=data_dir,
        split=subset,
        # split='train[:0.01%]',
        shuffle_files=shuffle_buffer_size is not None,
        **kwargs)

    ds = ds.ignore_errors()
    # ds = ds[split]
    if repeat:
        ds = ds.repeat()
    ds = ds.map(
        functools.partial(
            add_tracks,
            train_size=train_size,
            vflip=vflip,
            random_crop=random_crop,
            tracks_to_sample=tracks_to_sample,
            sampling_stride=sampling_stride,
            max_seg_id=max_seg_id,
            max_sampled_frac=max_sampled_frac),
        num_parallel_calls=num_parallel_point_extraction_calls)
    if shuffle_buffer_size is not None:
        ds = ds.shuffle(shuffle_buffer_size)

    ds = ds.batch(batch_size)

    if color_augmentation:
        ds = add_default_data_augmentation(ds)
    ds = tfds.as_numpy(ds)

    it = iter(ds)
    while True:
        data = next(it)
        yield data


class KubricData:
    def __init__(
            self, 
            data_dir,
            crop_size=(256, 256),
            N=768,
            S=24,
            S_load=24,
            subset='train[:99.0%]',
            **kwargs
        ):
        self.H = 256 # image size in dataset
        self.W = 256
        self.S = S
        self.N = N
        self.S_load = S_load
        self.crop_size = crop_size
        self.rH = crop_size[0]
        self.rW = crop_size[1]
        self.subset=subset
        match = re.search(r':(\d+(?:\.\d+)?)%', subset)
        print(subset)
        print(match)
        assert match != None
        self.dataset_length = int(float(match.group(0).strip(':').strip('%'))*100)
        print(f'dataset_length: {self.dataset_length}')

        self.data = create_point_tracking_dataset(
            data_dir=data_dir,
            subset=self.subset,
            **kwargs
        )
      
    def __getitem__(self, idx):
        gotit = False
        try:
            batch_all = next(self.data)
            sample, gotit = self.getitem_helper(batch_all, idx)
        except:
            pass

        if not gotit:
            print('warning: sampling failed')
            # fake sample, so we can still collate
            sample = {
                'scale':torch.tensor([0,0],dtype=torch.float),
                'images_path':'',
                'images': torch.zeros((self.S, 3, self.crop_size[0], self.crop_size[1])),
                'occs': torch.zeros((self.S, 1, self.crop_size[0], self.crop_size[1]), dtype=torch.uint8),
                
                # 'masks': torch.zeros((self.S, 1, self.crop_size[0], self.crop_size[1])),
                'trajs': torch.zeros((self.S, self.N, 2)),
                'visibles': torch.zeros((self.S, self.N)).bool(),
                'valids': torch.zeros((self.S, self.N)).bool(),
                'dataset_name': 'movi-e',
                'scene_name': 'None',
                # 'sequence_names': ['None'] * self.S,
                # 'video_names': 'None',
            }
            
        return sample

       
        # batch = [None]
        # torch.distributed.scatter_object_list(batch, batch_list, src=0)
        # return batch[0]
    
    def getitem_helper(self, batch_all, index):
        sample = None
        gotit = False
        # load images
        imgs = batch_all['video'][0] # 24,256,256,3
        imgs = torch.tensor(imgs, dtype=torch.float)
        # resize imagees to 256x256
        imgs = torch.nn.functional.interpolate(imgs.permute(0, 3, 1, 2), size=(self.rH, self.rW), mode='bilinear')
        imgs = (imgs+1)/2.
        scale = torch.tensor([self.W/self.rW, self.H/self.rH], dtype=torch.float)
        
        # 2.load trajs
        annos = batch_all
        trajs = annos['target_points'][0] # N, F, 2
        occluded = annos['occluded'][0] # N, F, 2
        trajs = trajs[:, :self.S_load]
        occluded = occluded[:, :self.S_load]
        trajs = torch.from_numpy(trajs).float()
        occluded = torch.from_numpy(occluded)
        trajs = trajs.permute(1,0,2) # F, N, 2
        trajs = trajs/scale # x, y order
        occluded = occluded.permute(1,0) # F, N
        vis = ~occluded

        # 3.(optional)check corner case
        valids = (trajs[:,:,0] >= 0) & (trajs[:,:,0] < self.rW) & (trajs[:,:,1] >= 0) & (trajs[:,:,1] < self.rH)
        valids = valids & vis
        
        # 4. sample valid trajs
        # sample idx from bool type valids[0]
        if valids[0].sum()<=self.N:
            return sample, gotit
        sampled_idx = torch.multinomial(valids[0].float(), self.N, replacement=False)
        
        trajs = trajs[:, sampled_idx]
        vis = vis[:, sampled_idx]
        valids = valids[:, sampled_idx]
        
        # # hard case mining
        # sampled_idx = torch.multinomial(valids[0].float(), self.N*5, replacement=False)
        # trajs = trajs[:, sampled_idx]
        # vis = vis[:, sampled_idx]
        # valids = valids[:, sampled_idx]
        # delta_x_mah = abs(trajs[1:] - trajs[:-1]).sum(-1).sum(0) 
        # index = np.argsort(-delta_x_mah) # decent order
        # # random select N points from (0, index//2)
        # hard_num = int(self.N/4*3)
        # hard_index = np.random.choice(index[:len(index)//4], hard_num, replace=False) 
        # other_index = np.random.choice(index[len(index)//4:], self.N - hard_num, replace=False) 
        # index = np.concatenate([hard_index, other_index]) # F N 2
        # trajs = trajs[:, index]
        # vis = vis[:, index]
        # valids = valids[:, index]

        # 4.return samples
        ############### Finished ################
        # extend frames by duplicate:
        ext_list = [i%self.S_load for i in range(self.S)]
        imgs = imgs[ext_list]
        trajs = trajs[ext_list]
        vis = vis[ext_list]
        valids = valids[ext_list]

        sample = {
            # 'cur_rgb_path': cur_rgb_path,
            # 'img_names': img_names,
            'scale': scale,
            'images_path': 'foo',
            'images': imgs,
            'occs': (1-vis.float()),

            'trajs': trajs, # S=4, N=768, 2
            'visibles': vis.bool(), # [S, N, 1] # vis, # [Batch, here none] S 1 H W
            'valids': valids.bool(),
            'dataset_name': 'movi-e',
            'scene_name': 'foo_foo',
            # 'sequence_names': img_names,
            # 'video_names': video_name,
        }
        return sample, True

    def get_mask(self, points, frame_id):
        ''' select points on the first frame
        Inputs:
            points: torch.Tensor, shape (N, 3)
        Outputs:
            points: torch.Tensor, shape (N, 3), assume point[:,:,0] == 0
        '''
        mask = points[..., 0] == frame_id
        return mask
    
    def __len__(self):
        return self.dataset_length


if __name__ == '__main__':
    
    import torch.nn as nn
    import lightning as L
    from lightning.pytorch.strategies import DDPStrategy

    class Model(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = nn.Linear(256 * 256 * 3 * 24, 1)

        def forward(self, x):
            return self.model(x)

        def training_step(self, batch, batch_idx):
            breakpoint()
            x = batch['images']
            x = x.reshape(x.shape[0], -1)
            y = self(x)
            return y

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)
    
    model = Model()

    trainer = L.Trainer(accelerator="cpu", strategy=DDPStrategy(), max_steps=1000, devices=1)

    dataloader = KubricData(
        data_dir='data/panning_movie', 
        batch_size=1, # * trainer.world_size,
        # world_size=trainer.world_size,
        S=24,
        N=20,
        crop_size=(512,512),
    )

    trainer.fit(model, dataloader)
