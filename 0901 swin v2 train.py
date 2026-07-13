
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, auc
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import models, transforms

from sklearn.model_selection import KFold
from dataset0702 import CustomDataset
from FLOSS import FocalLoss,WeightedFocalLoss
from torch.optim.lr_scheduler import StepLR
import matplotlib
import torch.nn.functional as F
import torchvision.models as models
from transformers import SwinForImageClassification, SwinConfig
from transformers import get_cosine_schedule_with_warmup
matplotlib.use('Agg')

# Define the transform and other data loading parts
transform = transforms.Compose([
    transforms.RandomResizedCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Assume CustomDataset and transform are defined properly
mydataset = CustomDataset(image_dir='E:\\5folds\\12345', label_dir='E:\\0707test label', transform=transform)

batch_size = 32
num_epochs = 200
num_training_steps = num_epochs * 86

kfold = KFold(n_splits=10, shuffle=True, random_state=42)

# Using binary cross-entropy loss function
criterion =WeightedFocalLoss()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

import torch
import torch.nn as nn
from transformers import Swinv2Config , Swinv2ForImageClassification
from torchvision import models

# 1. 首先获取预训练模型的配置
config = Swinv2Config.from_pretrained("microsoft/swinv2-tiny-patch4-window8-256")
# 2. 修改配置中的图像大小
config.image_size = 256
class SwinTransformerV2Classifier ( nn.Module ):
    def __init__(self , num_classes=7 , pretrained=True):
        super ( SwinTransformerV2Classifier , self ).__init__ ()

        # 使用Swin Transformer V2作为主干网络
        if pretrained:
            # 使用预训练的SwinV2模型
            self.swin = Swinv2ForImageClassification.from_pretrained (
                "microsoft/swinv2-tiny-patch4-window8-256" ,
                num_labels=num_classes ,
                ignore_mismatched_sizes=True  # 允许调整分类头
            )
        else:
            # 自定义配置创建SwinV2模型
            self.config = Swinv2Config (
                image_size=128,
                patch_size=4 ,
                num_channels=3 ,
                embed_dim=96 ,
                depths=[2 , 2 , 6 , 2] ,
                num_heads=[3 , 6 , 12 , 24] ,
                window_size=8 ,
                num_labels=num_classes ,
                hidden_dropout_prob=0.1 ,
                attention_probs_dropout_prob=0.1
            )
            self.swin = Swinv2ForImageClassification ( self.config )

        # 如果需要，可以添加额外的分类头
        self.custom_classifier = nn.Sequential (
            nn.Dropout ( 0.3 ) ,
            nn.Linear ( self.swin.config.hidden_size , 512 ) ,
            nn.ReLU () ,
            nn.Dropout ( 0.2 ) ,
            nn.Linear ( 512 , num_classes )
        )

        # 使用自定义分类头替换原始分类头
        self.swin.classifier = self.custom_classifier

    def forward(self , x):
        return self.swin ( x ).logits


# 创建模型实例
model = SwinTransformerV2Classifier ( num_classes=7 )
print ( model )


print(model)
# 是否加载保存好的模型权重
use_saved_weights = False  # 设置为True表示加载保存的权重，False表示从头开始训练

if use_saved_weights:
    checkpoint_path = "0826p.pth"
    if torch.cuda.is_available():
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

    model.load_state_dict(checkpoint)
    print(f"Model weights loaded from {checkpoint_path}")
# Move model to appropriate device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Optimizer and scheduler setup
optimizer = optim.AdamW(
    model.parameters(),
    lr=2e-5,                # 对于微调，学习率通常设置较小
    weight_decay=0.01,      # 权重衰减，防止过拟合
    betas=(0.9, 0.999)      # 通常使用默认值
)
lr_scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * num_training_steps),  # 比如 0.1 * 12500 = 1250步用于预热
    num_training_steps=num_training_steps             # 总步数为12500步
)
import numpy as np
from sklearn.metrics import accuracy_score , f1_score , roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Perform 5-fold cross-validation
for fold , (train_idx , val_idx) in enumerate ( kfold.split ( np.arange ( len ( mydataset ) ) ) ):
    print ( f"Fold {fold + 1}/{kfold.n_splits}" )

    # Create training and validation subsets
    train_subset = torch.utils.data.Subset ( mydataset , train_idx )
    val_subset = torch.utils.data.Subset ( mydataset , val_idx )

    # Data loaders
    train_dataloader = DataLoader ( train_subset , batch_size=batch_size , shuffle=True )
    val_dataloader = DataLoader ( val_subset , batch_size=batch_size , shuffle=False )



    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score , f1_score , roc_auc_score

    # 初始化存储所有折结果的列表
    all_fold_results = []

    # Perform 5-fold cross-validation
    for fold , (train_idx , val_idx) in enumerate ( kfold.split ( np.arange ( len ( mydataset ) ) ) ):
        print ( f"Fold {fold + 1}/{kfold.n_splits}" )

        # Create training and validation subsets
        train_subset = torch.utils.data.Subset ( mydataset , train_idx )
        val_subset = torch.utils.data.Subset ( mydataset , val_idx )

        # Data loaders
        train_dataloader = DataLoader ( train_subset , batch_size=batch_size , shuffle=True )
        val_dataloader = DataLoader ( val_subset , batch_size=batch_size , shuffle=False )

        # Move model to device and reinitialize for each fold
        model = SwinTransformerV2Classifier ()  # 重新初始化模型
        model.to ( device )
        optimizer = torch.optim.Adam ( model.parameters () , lr=1e-5 )

        # Track best models for each metric
        best_acc_score_fold = 0.0
        best_f1_score_fold = 0.0
        best_auc_score_fold = 0.0
        best_model_wts_acc_fold = None
        best_model_wts_f1_fold = None
        best_model_wts_auc_fold = None
        best_epoch_acc = 0
        best_epoch_f1 = 0
        best_epoch_auc = 0

        # Training and validation
        for epoch in range ( num_epochs ):
            model.train ()
            running_loss = 0.0
            all_preds_probs = []
            all_preds_labels = []
            all_true_labels = []

            for imgs , labels in tqdm ( train_dataloader , desc=f"Epoch {epoch + 1}/{num_epochs}" ):
                imgs , labels = imgs.to ( device ) , labels.to ( device )

                optimizer.zero_grad ()
                outputs = model ( imgs )

                loss = criterion ( outputs , labels )
                loss.backward ()
                optimizer.step ()

                running_loss += loss.item () * imgs.size ( 0 )

                # 计算预测概率和标签
                with torch.no_grad ():
                    preds_probs = F.softmax ( outputs , dim=1 )
                    preds_labels = torch.argmax ( preds_probs , dim=1 )

                all_preds_probs.append ( preds_probs.cpu ().numpy () )
                all_preds_labels.append ( preds_labels.cpu ().numpy () )
                all_true_labels.append ( labels.cpu ().numpy () )

            # Concatenate all predictions and labels
            all_preds_probs = np.concatenate ( all_preds_probs , axis=0 )
            all_preds_labels = np.concatenate ( all_preds_labels , axis=0 )
            all_true_labels = np.concatenate ( all_true_labels , axis=0 )

            # 确保标签格式正确
            if all_true_labels.ndim > 1:
                all_true_labels = np.argmax ( all_true_labels , axis=1 )

            if all_preds_labels.ndim > 1:
                all_preds_labels = np.argmax ( all_preds_labels , axis=1 )

            # Calculate training metrics
            train_loss = running_loss / len ( train_subset )
            train_acc = accuracy_score ( all_true_labels , all_preds_labels )

            # 计算AUC（处理多分类）
            if all_preds_probs.shape[1] == 2:
                train_auc = roc_auc_score ( all_true_labels , all_preds_probs[: , 1] )
            else:
                train_auc = roc_auc_score ( all_true_labels , all_preds_probs , multi_class='ovr' , average='macro' )

            train_f1_weighted = f1_score ( all_true_labels , all_preds_labels , average='weighted' )

            print ( f"Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                    f"Train AUC: {train_auc:.4f}, Train Weighted F1: {train_f1_weighted:.4f}" )

            # Validation mode
            model.eval ()
            val_loss = 0.0
            all_val_preds_probs = []
            all_val_preds_labels = []
            all_val_true_labels = []

            with torch.no_grad ():
                for imgs , labels in val_dataloader:
                    imgs , labels = imgs.to ( device ) , labels.to ( device )
                    outputs = model ( imgs )

                    loss = criterion ( outputs , labels )
                    val_loss += loss.item () * imgs.size ( 0 )

                    preds_probs = F.softmax ( outputs , dim=1 )
                    preds_labels = torch.argmax ( preds_probs , dim=1 )

                    all_val_preds_probs.append ( preds_probs.cpu ().numpy () )
                    all_val_preds_labels.append ( preds_labels.cpu ().numpy () )
                    all_val_true_labels.append ( labels.cpu ().numpy () )

            # Concatenate all validation predictions and labels
            all_val_preds_probs = np.concatenate ( all_val_preds_probs , axis=0 )
            all_val_preds_labels = np.concatenate ( all_val_preds_labels , axis=0 )
            all_val_true_labels = np.concatenate ( all_val_true_labels , axis=0 )

            # 确保验证标签格式正确
            if all_val_true_labels.ndim > 1:
                all_val_true_labels = np.argmax ( all_val_true_labels , axis=1 )

            if all_val_preds_labels.ndim > 1:
                all_val_preds_labels = np.argmax ( all_val_preds_labels , axis=1 )

            # Calculate validation metrics
            val_loss = val_loss / len ( val_subset )
            val_acc = accuracy_score ( all_val_true_labels , all_val_preds_labels )

            # 计算验证AUC
            if all_val_preds_probs.shape[1] == 2:
                val_auc = roc_auc_score ( all_val_true_labels , all_val_preds_probs[: , 1] )
            else:
                val_auc = roc_auc_score ( all_val_true_labels , all_val_preds_probs , multi_class='ovr' ,
                                          average='macro' )

            val_f1_weighted = f1_score ( all_val_true_labels , all_val_preds_labels , average='weighted' )

            print ( f"Epoch {epoch + 1} - Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                    f"Val AUC: {val_auc:.4f}, Val Weighted F1: {val_f1_weighted:.4f}" )

            # Save best models for each metric
            if val_acc > best_acc_score_fold:
                best_acc_score_fold = val_acc
                best_model_wts_acc_fold = model.state_dict ().copy ()
                best_epoch_acc = epoch + 1
                print ( f"New best ACC model found at epoch {epoch + 1}: {val_acc:.4f}" )

            if val_f1_weighted > best_f1_score_fold:
                best_f1_score_fold = val_f1_weighted
                best_model_wts_f1_fold = model.state_dict ().copy ()
                best_epoch_f1 = epoch + 1
                print ( f"New best F1 model found at epoch {epoch + 1}: {val_f1_weighted:.4f}" )

            if val_auc > best_auc_score_fold:
                best_auc_score_fold = val_auc
                best_model_wts_auc_fold = model.state_dict ().copy ()
                best_epoch_auc = epoch + 1
                print ( f"New best AUC model found at epoch {epoch + 1}: {val_auc:.4f}" )

        # 保存当前折的最佳结果
        fold_results = {
            'fold': fold + 1 ,
            'best_acc': best_acc_score_fold ,
            'best_f1': best_f1_score_fold ,
            'best_auc': best_auc_score_fold ,
            'best_epoch_acc': best_epoch_acc ,
            'best_epoch_f1': best_epoch_f1 ,
            'best_epoch_auc': best_epoch_auc
        }
        all_fold_results.append ( fold_results )

        # Save the best model weights for each metric in this fold
        print ( f"\nFold {fold + 1} Best Results:" )
        print ( f"Best ACC: {best_acc_score_fold:.4f} (Epoch {best_epoch_acc})" )
        print ( f"Best F1: {best_f1_score_fold:.4f} (Epoch {best_epoch_f1})" )
        print ( f"Best AUC: {best_auc_score_fold:.4f} (Epoch {best_epoch_auc})" )

        # Save all three best models
        torch.save ( best_model_wts_acc_fold , f'10foldsbest_model_acc_fold_{fold + 1}.pth' )
        torch.save ( best_model_wts_f1_fold , f'10foldsbest_model_f1_fold_{fold + 1}.pth' )
        torch.save ( best_model_wts_auc_fold , f'10foldsst_model_auc_fold_{fold + 1}.pth' )

        print ( f"Saved best models for fold {fold + 1}" )
        print ( "-" * 80 )

    print ( "5-Fold Cross-Validation Complete!" )

    # 在绘图前设置全局字体
    plt.rcParams['font.family'] = 'Arial'  # 设置字体家族
    plt.rcParams['font.size'] = 12  # 设置默认字体大小
    plt.rcParams['font.weight'] = 'normal'  # 设置默认字体粗细
    # ==================== 可视化部分 ====================
    def plot_cv_results(all_fold_results):
        """绘制五折交叉验证结果的箱线图和柱状图"""
        # 准备数据
        acc_values = [result['best_acc'] for result in all_fold_results]
        f1_values = [result['best_f1'] for result in all_fold_results]
        auc_values = [result['best_auc'] for result in all_fold_results]

        # 创建图形
        fig , (ax1 , ax2) = plt.subplots ( 1 , 2 , figsize=(15 , 6) )

        # 1. 箱线图
        data_for_boxplot = []
        for i , (acc , f1 , auc) in enumerate ( zip ( acc_values , f1_values , auc_values ) ):
            data_for_boxplot.extend ( [
                {'Metric': 'ACC' , 'Value': acc , 'Fold': f'Fold {i + 1}'} ,
                {'Metric': 'F1' , 'Value': f1 , 'Fold': f'Fold {i + 1}'} ,
                {'Metric': 'AUC' , 'Value': auc , 'Fold': f'Fold {i + 1}'}
            ] )

        df = pd.DataFrame ( data_for_boxplot )
        sns.boxplot ( x='Metric' , y='Value' , data=df , ax=ax1 , palette='Set2' )
        sns.stripplot ( x='Metric' , y='Value' , data=df , color='black' , alpha=0.6 , ax=ax1 , jitter=True )
        ax1.set_title ( 'The distribution of best performance metrics in 5-fold cross-validation\n(Box plot)' , fontsize=14 , fontweight='bold' )
        ax1.set_ylabel ( 'score' , fontsize=12 )
        ax1.set_ylim ( 0 , 1 )
        ax1.grid ( True , alpha=0.3 )

        # 在箱线图上添加数值标签
        for i , metric in enumerate ( ['ACC' , 'F1' , 'AUC'] ):
            metric_data = df[df['Metric'] == metric]['Value']
            ax1.text ( i , metric_data.max () + 0.02 , f'{metric_data.mean ():.3f}±{metric_data.std ():.3f}' ,
                       ha='center' , va='bottom' , fontweight='bold' , fontsize=10 )

        # 2. 柱状图带误差棒
        metrics = ['ACC' , 'F1' , 'AUC']
        means = [np.mean ( acc_values ) , np.mean ( f1_values ) , np.mean ( auc_values )]
        stds = [np.std ( acc_values ) , np.std ( f1_values ) , np.std ( auc_values )]

        bars = ax2.bar ( metrics , means , yerr=stds , capsize=10 , alpha=0.7 ,
                         color=['skyblue' , 'lightgreen' , 'lightcoral'] )
        ax2.set_title ( 'Average performance ± standard deviation in 5-fold cross-validation\n(Bar chart)' , fontsize=14 , fontweight='bold' )
        ax2.set_ylabel ( 'Average score ± standard deviation' , fontsize=12 )
        ax2.set_ylim ( 0 , 1 )
        ax2.grid ( True , alpha=0.3 , axis='y' )

        # 在柱状图上添加数值标签
        for i , (mean , std) in enumerate ( zip ( means , stds ) ):
            ax2.text ( i , mean + 0.02 , f'{mean:.3f}±{std:.3f}' ,
                       ha='center' , va='bottom' , fontweight='bold' , fontsize=10 )

        plt.tight_layout ()
        plt.savefig ( 'cv_results_visualization.png' , dpi=300 , bbox_inches='tight' )
        plt.show ()

        return means , stds


    def print_summary_statistics(all_fold_results):
        """打印详细的统计摘要"""
        acc_values = [result['best_acc'] for result in all_fold_results]
        f1_values = [result['best_f1'] for result in all_fold_results]
        auc_values = [result['best_auc'] for result in all_fold_results]

        print ( "\n" + "=" * 60 )
        print ( "五折交叉验证详细统计摘要" )
        print ( "=" * 60 )

        print ( f"\nACC: {np.mean ( acc_values ):.4f} ± {np.std ( acc_values ):.4f}" )
        print ( f"  范围: [{np.min ( acc_values ):.4f} - {np.max ( acc_values ):.4f}]" )
        print ( f"  最佳折: Fold {np.argmax ( acc_values ) + 1} ({np.max ( acc_values ):.4f})" )

        print ( f"\nF1: {np.mean ( f1_values ):.4f} ± {np.std ( f1_values ):.4f}" )
        print ( f"  范围: [{np.min ( f1_values ):.4f} - {np.max ( f1_values ):.4f}]" )
        print ( f"  最佳折: Fold {np.argmax ( f1_values ) + 1} ({np.max ( f1_values ):.4f})" )

        print ( f"\nAUC: {np.mean ( auc_values ):.4f} ± {np.std ( auc_values ):.4f}" )
        print ( f"  范围: [{np.min ( auc_values ):.4f} - {np.max ( auc_values ):.4f}]" )
        print ( f"  最佳折: Fold {np.argmax ( auc_values ) + 1} ({np.max ( auc_values ):.4f})" )

        # 计算稳定性指标
        stability_acc = (1 - np.std ( acc_values ) / np.mean ( acc_values )) * 100
        stability_f1 = (1 - np.std ( f1_values ) / np.mean ( f1_values )) * 100
        stability_auc = (1 - np.std ( auc_values ) / np.mean ( auc_values )) * 100

        print ( f"\n稳定性指标:" )
        print ( f"  ACC稳定性: {stability_acc:.1f}%" )
        print ( f"  F1稳定性: {stability_f1:.1f}%" )
        print ( f"  AUC稳定性: {stability_auc:.1f}%" )


    # 执行可视化
    means , stds = plot_cv_results ( all_fold_results )
    print_summary_statistics ( all_fold_results )

    # 保存详细结果到CSV文件
    results_df = pd.DataFrame ( all_fold_results )
    results_df.to_csv ( '10foldscv_detailed_results.csv' , index=False )
    print ( f"\n详细结果已保存到: 10folds-cv_detailed_results.csv" )
    print ( f"可视化图表已保存到: 10folds_results_visualization.png" )