#230511627 金炫辰
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os  # 添加这行导入
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("正在加载iris.xlsx文件...")

try:
    # 从当前目录加载数据
    df = pd.read_excel("iris.xlsx")
    print("文件加载成功！")
    print(f"数据形状: {df.shape}")
    
    # 显示数据前几行
    print("\n数据前5行:")
    print(df.head())
    
    # 检查基本信息
    print("\n数据基本信息:")
    print(df.info())
    
    print("\n目标变量分布:")
    print(df['target'].value_counts())
    
    # 特征与标签分离
    X = df.drop(columns=['target'])
    y = df['target']
    
    # 将标签编码为数字
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    print(f"\n训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 定义评估函数
    def evaluate_model(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        print(f"\n{name} 准确率: {acc:.4f}")
        print(f"分类报告:")
        print(classification_report(y_true, y_pred, target_names=le.classes_))
        
        # 绘制混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title(f'{name} - 混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.show()
        
        return acc
    
    # 1. 装袋法（Bagging）
    print("\n" + "="*50)
    print("训练装袋法模型...")
    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=3),
        n_estimators=50,
        random_state=42
    )
    bagging.fit(X_train, y_train)
    y_pred_bagging = bagging.predict(X_test)
    acc_bagging = evaluate_model("装袋法", y_test, y_pred_bagging)
    
    # 2. 提升法（Boosting）- AdaBoost
    print("\n" + "="*50)
    print("训练提升法模型...")
    boosting = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50,
        random_state=42
    )
    boosting.fit(X_train, y_train)
    y_pred_boosting = boosting.predict(X_test)
    acc_boosting = evaluate_model("提升法(AdaBoost)", y_test, y_pred_boosting)
    
    # 3. 随机森林（Random Forest）
    print("\n" + "="*50)
    print("训练随机森林模型...")
    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=3,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = evaluate_model("随机森林", y_test, y_pred_rf)
    
    # 模型比较可视化
    print("\n" + "="*50)
    print("模型性能比较:")
    
    models = ['装袋法', '提升法', '随机森林']
    accuracies = [acc_bagging, acc_boosting, acc_rf]
    
    # 创建比较图表
    plt.figure(figsize=(12, 5))
    
    # 准确率比较柱状图
    plt.subplot(1, 2, 1)
    bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral'])
    plt.ylim(0.8, 1.0)
    plt.ylabel('准确率')
    plt.title('集成学习方法准确率比较')
    
    # 添加准确率数值标签
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.4f}', ha='center', va='bottom')
    
    # 特征重要性比较（随机森林）
    plt.subplot(1, 2, 2)
    feature_importance = rf.feature_importances_
    features = X.columns
    plt.barh(features, feature_importance, color='steelblue')
    plt.xlabel('特征重要性')
    plt.title('随机森林特征重要性')
    
    plt.tight_layout()
    plt.show()
    
    # 输出详细比较结果
    print("\n" + "="*60)
    print("集成学习方法在鸢尾花数据集上的综合比较")
    print("="*60)
    
    results_df = pd.DataFrame({
        '方法': models,
        '准确率': accuracies,
        '特点': [
            '通过自助采样降低方差，适合高方差模型',
            '逐步修正错误，对噪声敏感但能提升弱分类器',
            '兼具装袋和特征随机性，稳定且抗过拟合'
        ]
    })
    
    print(results_df.to_string(index=False))
    
    # 找出最佳模型
    best_idx = np.argmax(accuracies)
    print(f"\n🎯 最佳模型: {models[best_idx]} (准确率: {accuracies[best_idx]:.4f})")
    
    # 模型特点总结
    print("\n📊 方法特点总结:")
    print("1. 装袋法(Bagging): 减少方差，对决策树等高方差模型效果显著")
    print("2. 提升法(Boosting): 减少偏差，逐步改进，但对噪声敏感") 
    print("3. 随机森林: 装袋法的扩展，增加特征随机性，通常表现最优")
    
except FileNotFoundError:
    print("错误: 在当前目录下未找到 'iris.xlsx' 文件")
    print("请确保文件位于当前工作目录中")
    print("当前工作目录:", os.getcwd())  # 现在这行可以正常工作了
except Exception as e:
    print(f"发生错误: {e}")
    import traceback
    traceback.print_exc()
    