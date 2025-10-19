# 230511627金炫辰
# 读取同级目录 iris.xlsx，出三张中文可视化图

import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')               # ① 强制弹窗
import matplotlib.pyplot as plt

# 中文全局设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读数据
df = pd.read_excel('iris.xlsx')
df['species'] = df['target'].map({'setosa': '山鸢尾',
                                   'versicolor': '变色鸢尾',
                                   'virginica': '维吉尼亚鸢尾'})

# 2. 散点图
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x='petal_length', y='petal_width',
                hue='species', palette='Set2')
plt.title('花瓣长度 vs 花瓣宽度')
plt.xlabel('花瓣长度 (cm)')
plt.ylabel('花瓣宽度 (cm)')
plt.legend(title='鸢尾花种类')
plt.grid(True)
plt.tight_layout()
plt.savefig('1散点图.png', dpi=300)
plt.show()

# 3. 箱线图
df_melt = df.melt(id_vars='species',
                  value_vars=['sepal_length', 'sepal_width',
                              'petal_length', 'petal_width'],
                  var_name='特征', value_name='数值')
plt.figure(figsize=(9, 6))
sns.boxplot(data=df_melt, x='特征', y='数值', hue='species', palette='pastel')
plt.title('各特征数值分布箱线图')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('2箱线图.png', dpi=300)
plt.show()

# 4. 热力图
corr = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f",
            xticklabels=['花萼长', '花萼宽', '花瓣长', '花瓣宽'],
            yticklabels=['花萼长', '花萼宽', '花瓣长', '花瓣宽'])
plt.title('特征相关系数热力图')
plt.tight_layout()
plt.savefig('3热力图.png', dpi=300, bbox_inches='tight')
plt.show()