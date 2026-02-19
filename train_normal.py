import random

import torch
import torch.optim as optim
from torch.optim import lr_scheduler
import torch.nn as nn
import torch.utils.data as data
import torch.nn.functional as F
from torch.autograd import Variable as V
import cv2
import os
import math
import warnings

from torch.utils.data import random_split
from tqdm import tqdm
import numpy as np
from time import time
from shutil import copyfile, move
from models.networks.TransUnet import get_transNet
from framework import MyFrame
from loss.diceloss import DiceBCELoss
from loss.diceloss import DiceLoss
from metrics.iou import iou_pytorch
# from eval import eval_func, eval_new
from data import ImageFolder
from inference import TTAFrame
from tensorboardX import SummaryWriter
from eval.metric_calculate import *

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = 'True'
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
data_root = r"D:\data\da\build"

weight_path = 'weight/unet1.pth'
save_weight_path = 'weights/'
model_name = "train_build"
log_path = 'logs/'

mode = 'train'

train_batch_size = 1
val_batch_size = 1
def train(Model=None):



    pre_model = None
    batch_size = 2
    lr = 0.001
    epoch_num = 100


    warnings.filterwarnings("ignore")

    ###solver = MyFrame(Model, Dice_bce_loss, float(lr))
    solver = MyFrame(Model, DiceBCELoss, float(lr))                   ########################################################

    if os.path.exists(weight_path):
        net.load_state_dict(torch.load(weight_path))
        print('successful load weight！')
    else:
        print('not successful load weight')



    train_dataset = ImageFolder(data_root, mode=mode)

    train_size = int(0.8 * len(train_dataset))
    val_size = int(0.1 * len(train_dataset))
    test_size = len(train_dataset) - train_size - val_size
    # 划分训练集、验证集和测试集
    train_dataset, val_dataset, test_dataset = random_split(train_dataset, [train_size, val_size, test_size])

    data_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=0)

    val_data_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0)

    """
    test_data_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0)
    """

    writer = SummaryWriter('./record')
    mylog = open(log_path + model_name + '.log', 'w')
    tic = time()
    device = torch.device('cuda:0')
    no_optim = 0
    total_epoch = int(epoch_num)
    train_epoch_best_loss = 100.
    val_epoch_best_loss = 100.

    # criteon = nn.CrossEntropyLoss().to(device)
    criteon = DiceBCELoss()
    # iou_criteon = SoftIoULoss(2)
    scheduler = solver.lr_strategy()

    for epoch in range(1, total_epoch + 1):
        print('---------- Epoch:' + str(epoch) + ' ----------')
        data_loader_iter = data_loader
        train_epoch_loss = 0
        print('Train:')
        tqdm_ = tqdm(data_loader_iter, ncols=100, total=len(data_loader_iter))
        for img, mask in tqdm_:
            solver.set_input(img, mask)
            train_loss = solver.optimize()
            train_epoch_loss += train_loss
            tqdm_.set_postfix(loss=train_loss)
        train_epoch_loss /= len(data_loader_iter)
        print(train_epoch_loss)
        val_data_loader_num = iter(val_data_loader)
        test_epoch_loss = 0
        test_mean_iou = 0
        val_pre_list = []
        val_mask_list = []
        epoch_precision = 0
        epoch_dice = 0
        epoch_recall = 0
        epoch_jc = 0
        print('Validation:')
        for val_img, val_mask in tqdm(val_data_loader_num, ncols=100, total=len(val_data_loader_num)):
            val_img, val_mask = val_img.to(device), val_mask.cpu()
            val_mask[np.where(val_mask > 0)] = 1
            val_mask = val_mask.squeeze(0)
            predict = solver.test_one_img(val_img)

            predict_temp = torch.from_numpy(predict).unsqueeze(0)
            predict_use = V(predict_temp.type(torch.FloatTensor), volatile=True)
            val_use = V(val_mask.type(torch.FloatTensor), volatile=True)

            test_epoch_loss += criteon.forward(val_use,predict_use)

            predict_use = predict_use.squeeze(0)
            predict_use = predict_use.unsqueeze(1)
            predict_use[predict_use >= 0.5] = 1
            predict_use[predict_use < 0.5] = 0
            predict_use = predict_use.type(torch.LongTensor)
            val_use = val_use.squeeze(1).type(torch.LongTensor)
            test_mean_iou += iou_pytorch(predict_use, val_use)

            # 进度条显示loss，和其他参数
            precision, recall, dice, jc = metric_val(predict_temp, val_mask)
            epoch_precision += precision
            epoch_dice += recall
            epoch_recall += dice
            epoch_jc += jc
            tqdm_.set_postfix(val_loss=test_epoch_loss, precision=precision, recall=recall, dice=dice, jc=jc)
        #batch_iou = test_mean_iou / len(val_data_loader_num)
        val_loss = test_epoch_loss / len(val_data_loader_num)

        epoch_precision /= len(val_data_loader_num)
        epoch_dice /= len(val_data_loader_num)
        epoch_recall /= len(val_data_loader_num)
        epoch_jc /= len(val_data_loader_num)
        scheduler.step()
        print(f' --epoch--' + str(epoch) + '  --time:' + str(int(time() - tic)) + '\n'
              ' --learn_rate:' + str(scheduler.get_lr()[0]) + ' --val_loss:' + str(val_loss.item()) + '\n' +
              ' --precision:' + str(epoch_precision) +
              ' --recall:' + str(epoch_recall) +
              ' --dice:' + str(epoch_dice) +
              ' --jc:' + str(epoch_jc) + '\n')
        mylog.write('--epoch:' + str(epoch) + '  --time:' + str(int(time() - tic)) + '  --learn_rate:' + str(scheduler.get_lr()[0]) + '  --train_loss:' + str(
            train_epoch_loss) + ' --val_loss:' + str(val_loss.item()) + ' --precision:' + str(epoch_precision) +
            ' --recall:' + str(epoch_recall) + ' --dice:' + str(epoch_dice) +' --jc:' + str(epoch_jc) + '\n')

        writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        writer.add_scalar('train_loss', train_epoch_loss, epoch)
        writer.add_scalar('val_loss', val_loss.item(), epoch)
        """
        writer.add_scalar('iou', batch_iou, epoch)
        mylog.write('********** ' + 'lr={:.10f}'.format(scheduler.get_lr()[0]) + ' **********' + '\n')
        mylog.write('--epoch:' + str(epoch) + '  --time:' + str(int(time() - tic)) + '  --train_loss:' + str(
            train_epoch_loss) + ' --val_loss:' + str(val_loss.item()) + ' --val_iou:' + str(batch_iou.item()) + '\n')
        print('--epoch:', epoch, '  --time:', int(time() - tic), '  --train_loss:', train_epoch_loss, ' --val_loss:',
              val_loss.item(), ' --val_iou:', batch_iou.item())
        """
        if train_epoch_loss >= train_epoch_best_loss:
            no_optim += 1
        else:
            no_optim = 0
            train_epoch_best_loss = train_epoch_loss
            solver.save(save_weight_path + model_name + '_train_loss_best1.th')
        """
        if batch_iou >= val_best_iou:
            val_best_iou = batch_iou
            solver.save('weights/' + model_name + '_iou_best1.th')
        """
        if val_loss <= val_epoch_best_loss:
            val_epoch_best_loss = val_loss
            solver.save(save_weight_path + model_name + '_val_loss_best1.th')
        if no_optim > 10:
            if solver.old_lr < 5e-6:
                break
            solver.save(save_weight_path + model_name + 'loss_best_lr.th')
            no_optim = 0

        mylog.flush()

    # writer.add_graph(Model(), img)
    print('Train Finish !')
    mylog.close()

"""
    # evaluation
    # model_path = './weights/'+model_name + '_iou_best.th'
    model_path = './weights/' + model_name + '_train_loss_best.th'
    solver = TTAFrame(Model)
    solver.load(model_path)

    label_list = []
    pre_list = []
    for img, mask in tqdm(test_data_loader, ncols=20, total=len(test_data_loader)):
        mask[mask > 0] = 1
        mask = torch.squeeze(mask)
        mask = mask.numpy()
        mask = mask.astype(np.int)
        label_list.append(mask)

        img = torch.squeeze(img)
        img = img.numpy()
        pre = solver.test_one_img_from_path_8(img)
        pre[pre >= 4.0] = 255
        pre[pre < 4.0] = 0

        pre = pre.astype(np.int)
        pre[pre > 0] = 1
        pre_list.append(pre)

    eval_new(label_list, pre_list)"""


if __name__ == '__main__':
    net = get_transNet(1)
    #img = torch.randn((2, 3, 256, 256))
    #new = net(img)
    #print(img.shape)
    #print(new)
    train(net)
