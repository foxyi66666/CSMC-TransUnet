import torch
import torch.nn as nn
import functools
import torch.nn.functional as F
from models.networks.vit_seg_modeling import VisionTransformer as ViT_seg
from models.networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
#from vit_seg_modeling import VisionTransformer as ViT_seg
#from vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
import sys
sys.path.append(r'./models')



def get_transNet(n_classes):
    img_size = 256
    vit_patches_size = 16
    vit_name = 'R50-ViT-B_16'

    config_vit = CONFIGS_ViT_seg[vit_name]
    config_vit.n_classes = n_classes
    config_vit.n_skip = 3
    if vit_name.find('R50') != -1:
        config_vit.patches.grid = (int(img_size / vit_patches_size), int(img_size / vit_patches_size))
    net = ViT_seg(config_vit, img_size=img_size, num_classes=n_classes)
    return net

def check_sigmoid_in_model(net):
    for layer in net.children():
        if isinstance(layer, nn.Sigmoid):
            return True
        elif isinstance(layer, nn.Module):
            if check_sigmoid_in_model(layer):
                return True
    return False

if __name__ == '__main__':
    weight_path = r'D:\train_result\trans_csmc\test1\weights\train_build_val_loss_best1.th'
    net = get_transNet(1)
    net.load_state_dict(torch.load(weight_path))
    net.eval()
    print(net)

    """ if check_sigmoid_in_model(net):
        print("The model uses sigmoid activation.")
    else:
        print("The model does not use sigmoid activation.")
    print(net)
      net = get_transNet(2)
       
       img = torch.randn((2, 3, 256, 256))
       print(img.shape)
       segments = net(img)
       print(segments.size())
       # for edge in edges:
       #     print(edge.size())"""