import cv2
import pytorch_grad_cam
from ptflops import get_model_complexity_info
from pytorch_grad_cam.utils.image import show_cam_on_image
import torch
from models.networks.TransUnet import get_transNet
import tqdm
from torch import nn, optim
import torch
from torch.utils.data import DataLoader, random_split
import random
from eval.metric_calculate import metric_val
from data import *
from torchvision import transforms
from transunet_EMCAD.inference import TTAFrame


def oneHotPicture(file_path, save_path,target_layers):
    origin_img = cv2.imread(file_path)
    rgb_img = cv2.cvtColor(origin_img, cv2.COLOR_BGR2RGB)


    trans = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(256),
        transforms.CenterCrop(256)
    ])
    crop_img = trans(rgb_img)
    net_input = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))(crop_img).unsqueeze(0)


    canvas_img = (crop_img * 255).byte().numpy().transpose(1, 2, 0)

    canvas_img = cv2.cvtColor(canvas_img, cv2.COLOR_RGB2BGR)


    cam = pytorch_grad_cam.GradCAMPlusPlus(model=model.net, target_layers=target_layers)
    grayscale_cam = cam(net_input)
    #grayscale_cam = cam(input_tensor=net_input, target_category=1)
    grayscale_cam = grayscale_cam[0, :]


    src_img = np.float32(canvas_img) / 255
    visualization_img = show_cam_on_image(src_img, grayscale_cam, use_rgb=True)
    #cv2.imshow('feature map', visualization_img)
    #cv2.waitKey(0)
    cv2.imwrite(save_path, img=visualization_img)


if __name__=="__main__":
    weight_path = r'D:\train_result\trans_EMCAD\test1\weights\train_build_val_loss_best1.th'
    weight_path2 = r'D:\train_result\trans_EMCAD\test1\weights\train_build_train_loss_best1.th'
    folder_path = r'D:\data\da\build\val\images'
    savePath=r'D:\train_result\trans_EMCAD\test1\hotPicture'
    model = get_transNet(1)
    model.eval()

    # 指定输入张量的大小（例如 (3, 224, 224) 表示输入是 3 通道的 224x224 图像）
    flops, params = get_model_complexity_info(model, (3, 256, 256), as_strings=True, print_per_layer_stat=True)

    print("FLOPs:", flops)
    print("Parameters:", params)

    #model = TTAFrame(model)
    #model.load(weight_path)
    #for i in model.net.module._modules.items():
        #print(i)
"""    model.net.module.eval()
    target_layers = [model.net.module.segmentation_head[0]]

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        save_path = os.path.join(savePath, filename)

        oneHotPicture(file_path,save_path,target_layers)"""

        ###print(file_path)
        ###print(filename)
