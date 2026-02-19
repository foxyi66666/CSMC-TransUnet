from medpy import metric
import torch

"""
    这里传入的pred和gt从模型中预测出来后，
    需要使用pred.cpu().detach().numpy()，
    将数据转化为cpu上的numpy数据类型，
    同时在单目标分割中，传入的数据需要做二值化处理
"""
def calculate_metric_percase(pred, gt):

    precision = metric.binary.precision(pred, gt)
    recall = metric.binary.recall(pred, gt)
    dice = metric.binary.dc(pred, gt)  #Dice系数
    jc = metric.binary.jc(pred, gt)    #jc  iou
    try:
        # 可能会引发异常的代码
        hd = metric.binary.hd(pred, gt)
    except Exception as e:
        # 处理任何异常
        print(f"An error occurred: {e}")
        # 在发生异常时执行的代码
        hd = 4

    f1 = (2*precision*recall)/(precision+recall)

    #hd = metric.binary.hd95(pred, gt)
    #asd = metric.binary.asd(pred, gt)
    return precision, recall, dice, jc, hd, f1

def metric_val(predict, target):
    predict[predict > 0.5] = 1
    predict[predict <= 0.5] = 0
    target[target > 0.5] = 1
    target[target <= 0.5] = 0
    predict = predict.data.cpu().numpy()
    target = target.data.cpu().numpy()
    return calculate_metric_percase(predict, target)

"""def average_metric(predict, target):
    metric = []
    metric += metric_val(predict, target)
    return """

if __name__ == "__main__":
    for i in range(20):
        predict = torch.randn((2, 3, 256, 256))
        target = torch.randn((2, 3, 256, 256))

        print(metric_val(predict, target))