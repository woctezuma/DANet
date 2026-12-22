#!/usr/bin/env python
# -*- coding:utf-8 -*-
# Power by Zongsheng Yue 2020-07-10 14:38:39

'''
In this demo, we only test the model on one image of SIDD validation dataset.
The full validation dataset can be download from the following website:
    https://www.eecs.yorku.ca/~kamel/sidd/benchmark.php
'''

import argparse
import torch
from networks import UNetD
from scipy.io import loadmat
from skimage import img_as_float32, img_as_ubyte
from matplotlib import pyplot as plt
from utils import PadUNet, load_checkpoint

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='DANet+',
                                          help="Model selection: DANet or DANet+, (default:DANet+)")
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                                          help="Device used for inference (default: cuda if available, else cpu)")
parser.add_argument('--no_show', action='store_true', help="Do not display the result figure")
args = parser.parse_args()

device = torch.device(args.device)


# build the network
net = UNetD(3, wf=32, depth=5).to(device)

# load the pretrained model
if args.model.lower() == 'danet':
    net.load_state_dict(load_checkpoint('./model_states/DANet.pt', map_location='cpu')['D'])
else:
    net.load_state_dict(load_checkpoint('./model_states/DANetPlus.pt', map_location='cpu'))

# read the images
im_noisy = loadmat('./test_data/SIDD/noisy.mat')['im_noisy']
im_gt = loadmat('./test_data/SIDD/gt.mat')['im_gt']

# denoising
inputs = torch.from_numpy(img_as_float32(im_noisy).transpose([2,0,1])).unsqueeze(0).to(device)
with torch.autograd.no_grad():
    padunet = PadUNet(inputs, dep_U=5)
    inputs_pad = padunet.pad()
    outputs_pad = inputs_pad - net(inputs_pad)
    outputs = padunet.pad_inverse(outputs_pad)
    outputs.clamp_(0.0, 1.0)

im_denoise = img_as_ubyte(outputs.cpu().numpy()[0,].transpose([1,2,0]))

plt.subplot(1,3,1)
plt.imshow(im_noisy)
plt.title('Noisy Image')
plt.axis('off')
plt.subplot(1,3,2)
plt.imshow(im_gt)
plt.title('Gt Image')
plt.axis('off')
plt.subplot(1,3,3)
plt.imshow(im_denoise)
plt.title('Denoised Image')
plt.axis('off')
if not args.no_show:
    plt.show()

