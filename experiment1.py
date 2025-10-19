import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 学号和姓名
student_id = "230511627"
student_name = "金炫辰"

def load_data():
    """加载数据"""
    try:
        # 读取Excel文件
        df = pd.read_excel('1123.xlsx')
        print("数据加载成功！")
        print(f"数据形状: {df.shape}")
        print("\n前5行数据:")
        print(df.head())
        return df
    except FileNotFoundError:
        print("错误：找不到文件 '身高预测数据.xlsx'")
        print("请确保文件与Python脚本在同一目录下")
        return None

def question1(df):
    """题目1：绘制散点图"""
    print("\n" + "="*50)
    print("题目1：足长、步幅与身高的散点图")
    
    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 足长与身高的散点图
    ax1.scatter(df['足长'], df['身高'], alpha=0.5, color='blue')
    ax1.set_xlabel('足长 (cm)')
    ax1.set_ylabel('身高 (cm)')
    ax1.set_title(f'{student_id}_{student_name}\n足长与身高的关系')
    ax1.grid(True, alpha=0.3)
    
    # 步幅与身高的散点图
    ax2.scatter(df['步幅'], df['身高'], alpha=0.5, color='red')
    ax2.set_xlabel('步幅 (cm)')
    ax2.set_ylabel('身高 (cm)')
    ax2.set_title(f'{student_id}_{student_name}\n步幅与身高的关系')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{student_id}_{student_name}_散点图.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 分析结论
    print("\n散点图分析结论:")
    print("1. 从足长与身高的散点图可以看出，两者呈现明显的正相关关系")
    print("2. 从步幅与身高的散点图可以看出，两者也呈现正相关关系")
    print("3. 足长和步幅都与身高存在线性关系，适合建立线性回归模型")

def question2(df):
    """题目2：足长与身高的线性回归模型"""
    print("\n" + "="*50)
    print("题目2：足长与身高的线性回归模型")
    
    # 准备数据
    X_foot = df[['足长']].values
    y = df['身高'].values
    
    # 创建并训练模型
    model_foot = LinearRegression()
    model_foot.fit(X_foot, y)
    
    # 获取模型参数
    intercept_foot = model_foot.intercept_
    slope_foot = model_foot.coef_[0]
    
    # 输出模型方程
    print(f"足长与身高的线性回归方程:")
    print(f"身高 = {slope_foot:.4f} × 足长 + {intercept_foot:.4f}")
    
    # 预测值
    y_pred_foot = model_foot.predict(X_foot)
    
    # 绘制拟合直线
    plt.figure(figsize=(10, 6))
    plt.scatter(df['足长'], df['身高'], alpha=0.5, color='blue', label='实际数据')
    plt.plot(df['足长'], y_pred_foot, color='red', linewidth=2, label='拟合直线')
    plt.xlabel('足长 (cm)')
    plt.ylabel('身高 (cm)')
    plt.title(f'{student_id}_{student_name}\n足长与身高的线性回归模型')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{student_id}_{student_name}_足长回归模型.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return model_foot, X_foot, y, y_pred_foot

def question3(df):
    """题目3：步幅与身高的线性回归模型"""
    print("\n" + "="*50)
    print("题目3：步幅与身高的线性回归模型")
    
    # 准备数据
    X_stride = df[['步幅']].values
    y = df['身高'].values
    
    # 创建并训练模型
    model_stride = LinearRegression()
    model_stride.fit(X_stride, y)
    
    # 获取模型参数
    intercept_stride = model_stride.intercept_
    slope_stride = model_stride.coef_[0]
    
    # 输出模型方程
    print(f"步幅与身高的线性回归方程:")
    print(f"身高 = {slope_stride:.4f} × 步幅 + {intercept_stride:.4f}")
    
    # 预测值
    y_pred_stride = model_stride.predict(X_stride)
    
    # 绘制拟合直线
    plt.figure(figsize=(10, 6))
    plt.scatter(df['步幅'], df['身高'], alpha=0.5, color='green', label='实际数据')
    plt.plot(df['步幅'], y_pred_stride, color='orange', linewidth=2, label='拟合直线')
    plt.xlabel('步幅 (cm)')
    plt.ylabel('身高 (cm)')
    plt.title(f'{student_id}_{student_name}\n步幅与身高的线性回归模型')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{student_id}_{student_name}_步幅回归模型.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return model_stride, X_stride, y, y_pred_stride

def question4(model_foot, X_foot, y, y_pred_foot, model_stride, X_stride, y_pred_stride):
    """题目4：计算两个模型的准确率"""
    print("\n" + "="*50)
    print("题目4：模型准确率计算")
    
    # 方法A：手动计算R方
    # 足长模型
    ss_res_foot = np.sum((y - y_pred_foot) ** 2)
    ss_tot_foot = np.sum((y - np.mean(y)) ** 2)
    r2_foot_manual = 1 - (ss_res_foot / ss_tot_foot)
    
    # 步幅模型
    y_pred_stride_calc = model_stride.predict(X_stride)
    ss_res_stride = np.sum((y - y_pred_stride_calc) ** 2)
    ss_tot_stride = np.sum((y - np.mean(y)) ** 2)
    r2_stride_manual = 1 - (ss_res_stride / ss_tot_stride)
    
    # 方法B：使用模型自带方法
    r2_foot_auto = model_foot.score(X_foot, y)
    r2_stride_auto = model_stride.score(X_stride, y)
    
    print("足长模型准确率:")
    print(f"  手动计算 R² = {r2_foot_manual:.6f}")
    print(f"  自动计算 R² = {r2_foot_auto:.6f}")
    print(f"  残差平方和 = {ss_res_foot:.4f}")
    
    print("\n步幅模型准确率:")
    print(f"  手动计算 R² = {r2_stride_manual:.6f}")
    print(f"  自动计算 R² = {r2_stride_auto:.6f}")
    print(f"  残差平方和 = {ss_res_stride:.4f}")
    
    return r2_foot_auto, r2_stride_auto

def question5(r2_foot, r2_stride):
    """题目5：模型效果比较分析"""
    print("\n" + "="*50)
    print("题目5：模型效果比较分析")
    
    print(f"足长模型 R²: {r2_foot:.6f}")
    print(f"步幅模型 R²: {r2_stride:.6f}")
    
    if r2_foot > r2_stride:
        better_model = "足长模型"
        difference = r2_foot - r2_stride
    else:
        better_model = "步幅模型"
        difference = r2_stride - r2_foot
    
    print(f"\n分析结论:")
    print(f"1. {better_model}的预测准确率更高")
    print(f"2. 两个模型的R²值相差: {difference:.6f}")
    print(f"3. R²值越接近1，说明模型的拟合效果越好")
    
    # 更详细的分析
    print(f"\n详细分析:")
    if r2_foot > 0.8 and r2_stride > 0.8:
        print("两个模型都具有很好的预测能力")
    elif r2_foot > 0.6 or r2_stride > 0.6:
        print("模型具有一定的预测能力，但还有改进空间")
    else:
        print("模型的预测能力较弱，可能需要考虑其他特征或模型")
    
    print(f"足长模型的解释方差: {r2_foot*100:.2f}%")
    print(f"步幅模型的解释方差: {r2_stride*100:.2f}%")

def main():
    """主函数"""
    print("机器学习实验1：单变量线性回归")
    print(f"学号: {student_id}, 姓名: {student_name}")
    
    # 加载数据
    df = load_data()
    if df is None:
        return
    
    # 执行各个题目
    question1(df)  # 题目1：散点图
    
    # 题目2：足长模型
    model_foot, X_foot, y, y_pred_foot = question2(df)
    
    # 题目3：步幅模型
    model_stride, X_stride, y, y_pred_stride = question3(df)
    
    # 题目4：准确率计算
    r2_foot, r2_stride = question4(model_foot, X_foot, y, y_pred_foot, 
                                 model_stride, X_stride, y_pred_stride)
    
    # 题目5：模型比较分析
    question5(r2_foot, r2_stride)
    
    print("\n" + "="*50)
    print("实验完成！")
    print("已生成以下文件:")
    print(f"- {student_id}_{student_name}_散点图.png")
    print(f"- {student_id}_{student_name}_足长回归模型.png")
    print(f"- {student_id}_{student_name}_步幅回归模型.png")

if __name__ == "__main__":
    main()