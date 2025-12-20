import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score 


#=====================
# 1. 数据读取函数
#=====================
def load_dataset(filename):
    data = np.loadtxt(filename)
    X = data[:, :-1]   # 特征
    y = data[:, -1]    # 标签
    return X, y

#=====================
# 2. 缺失值处理函数
#   （缺失值替换为该列均值）
#=====================
def replace_nan_with_mean(X):
    for i in range(X.shape[1]):
        col = X[:, i]
        # 选择非0的数作为有效特征
        valid = col[col != 0]
        if len(valid) > 0:
            mean_val = np.mean(valid)
            col[col == 0] = mean_val
            X[:, i] = col
    return X

# =====================
# 3. 主流程：数据读取与预处理
# =====================

train_filename = r"E:\Github\logsitic\horseColicTest.txt"

test_filename = r"E:\Github\logsitic\horseColicTraining.txt"

X_train, y_train = load_dataset(train_filename)
X_test, y_test = load_dataset(test_filename)

X_train = replace_nan_with_mean(X_train)
X_test = replace_nan_with_mean(X_test)

print("训练集特征形状：", X_train.shape, " 训练集标签形状：", y_train.shape)
print("测试集特征形状：", X_test.shape, " 测试集标签形状：", y_test.shape)

# =====================
# 4. 构建并训练逻辑回归模型
# =====================

lr_model = LogisticRegression(
    max_iter=1000,    
    random_state=42, 
    solver='lbfgs'    
)

print("\n开始训练逻辑回归模型...")
lr_model.fit(X_train, y_train)

# =====================
# 5. 测试集预测
# =====================

y_pred = lr_model.predict(X_test)

print("\n前10个预测结果 vs 真实标签：")
for i in range(10):
    print(f"样本{i+1}：预测={y_pred[i]}, 真实={y_test[i]}")

# =====================
# 6. 计算并打印准确率
# =====================

test_accuracy = accuracy_score(y_test, y_pred)


# 打印最终准确率
print("\n===== 模型评估结果 =====")
print(f"测试集准确率：{test_accuracy:.4f}")  # 保留4位小数
