import pandas as pd
from tensorflow.keras.preprocessing import sequence
import jieba
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D
from tensorflow.keras import Input
import time
from sklearn import metrics
import os
import pickle

# ===================== 1. 大幅扩充训练数据（均衡+足量） =====================
# 正负样本各50条，总计100条（足够简单模型学习）
pos_data = [
    "我喜欢看科技新闻", "今天天气很好", "我买了一套新的房产", "这家餐厅的饭很好吃",
    "心情愉悦", "开心", "满意", "太棒了", "喜欢", "高兴", "新手机用着很舒服",
    "买到了心仪的房子", "科技新闻很有趣", "心情超好", "超喜欢这个礼物", "今天超开心",
    "新房子住着很舒服", "科技产品真好用", "看新闻很放松", "买到喜欢的东西",
    "心情美滋滋", "超棒的体验", "满意的购物", "开心的一天", "喜欢科技相关的内容",
    "新房产很满意", "天气好出门玩", "餐厅的菜超好吃", "手机用着顺手", "心仪的房子到手",
    "新闻内容很吸引人", "礼物很合心意", "心情一级棒", "体验感拉满", "购物超愉快",
    "科技改变生活", "新房子采光好", "天气晴朗心情好", "餐厅服务超棒", "手机性能好",
    "房子户型超喜欢", "新闻看得过瘾", "礼物超贴心", "心情愉悦极了", "超满意的一天",
    "科技新闻涨知识", "新房子很温馨", "天气超好适合出游", "餐厅性价比高", "手机续航棒"
]
neg_data = [
    "今天下雨了，心情很差", "这个产品不好用", "心情糟糕", "难过", "生气",
    "讨厌", "不开心", "很差", "失望", "郁闷", "下雨天出门太烦了",
    "心情差到极点", "产品体验极差", "失望透顶", "郁闷的一天", "今天心情超差",
    "产品用着不舒服", "下雨天太讨厌", "心情糟糕透了", "难过的一天", "生气到爆炸",
    "讨厌下雨天", "不开心的体验", "产品质量差", "失望的购物", "郁闷的心情",
    "下雨出门不方便", "产品设计不合理", "心情跌到谷底", "难过极了", "生气的一天",
    "讨厌这个产品", "不开心的一天", "质量差到离谱", "失望的体验", "郁闷到想哭",
    "下雨天没带伞", "产品用着卡", "心情烦躁", "难过的情绪", "生气的情绪",
    "讨厌出门下雨", "不开心的购物", "产品售后差", "失望的结果", "郁闷的周末",
    "下雨影响心情", "产品性价比低", "心情糟糕极了", "难过的时刻", "生气的瞬间"
]

# 构建均衡数据集
pos = pd.DataFrame(pos_data, columns=['text'])
neg = pd.DataFrame(neg_data, columns=['text'])
pos['mark'] = 1
neg['mark'] = 0
pn_all = pd.concat([pos, neg], ignore_index=True).sample(frac=1, random_state=42)  # 随机打乱

# ===================== 2. 统一预处理（和推理时完全对齐） =====================
pn_all['text'] = pn_all['text'].astype(str).str.strip()

# 精确分词+过滤标点
def cut_word(x):
    seg = jieba.lcut(x, cut_all=False)
    return [w for w in seg if w not in ['，', '。', '！', '？', ' ', '']]

pn_all['words'] = pn_all['text'].apply(cut_word)

# ===================== 3. 构建词汇表 =====================
all_words = []
for words in pn_all['words']:
    all_words.extend(words)
word_count = pd.Series(all_words).value_counts()
dicts = pd.DataFrame({
    'word': word_count.index,
    'id': range(1, len(word_count)+1)
}).set_index('word')

# 文本转ID
def get_sent(x):
    return [dicts.loc[w, 'id'] if w in dicts.index else 0 for w in x]

pn_all['sent'] = pn_all['words'].apply(get_sent)

# ===================== 4. 统一pad参数（和推理对齐） =====================
maxlen = 50
pn_all['sent'] = list(sequence.pad_sequences(
    pn_all['sent'], 
    maxlen=maxlen, 
    padding='pre',
    truncating='pre'
))

# ===================== 5. 划分均衡数据集 =====================
x_all = np.array(list(pn_all['sent']))
y_all = np.array(list(pn_all['mark']))
# 分层抽样，确保训练/测试集正负样本比例一致
x_train, x_test, y_train, y_test = train_test_split(
    x_all, y_all, 
    test_size=0.2, 
    random_state=42,
    stratify=y_all  # 分层抽样，关键！
)

print(f'总数据量：{len(pn_all)} | 训练集：{len(x_train)} | 测试集：{len(x_test)}')
print(f'训练集正样本：{sum(y_train)} | 负样本：{len(y_train)-sum(y_train)}')
print(f'测试集正样本：{sum(y_test)} | 负样本：{len(y_test)-sum(y_test)}')

# ===================== 6. 改用轻量模型（适合小数据） =====================
model = Sequential()
model.add(Input(shape=(maxlen,)))
# 轻量嵌入层
model.add(Embedding(input_dim=len(dicts)+1, output_dim=16, mask_zero=True))
model.add(GlobalAveragePooling1D())  # 全局平均池化，替代LSTM，更适合小数据
model.add(Dense(8, activation='relu'))
model.add(Dropout(0.1))  # 轻微dropout，避免过拟合
model.add(Dense(1, activation='sigmoid'))

# 编译模型（添加学习率调整）
model.compile(
    loss='binary_crossentropy', 
    optimizer='adam', 
    metrics=['accuracy']
)
model.summary()

# ===================== 7. 训练模型（增加epochs，监控验证集） =====================
timeA = time.time()
history = model.fit(
    x_train, y_train,
    batch_size=4,  # 极小batch，提升小数据学习效果
    epochs=15,     # 增加训练轮数
    validation_data=(x_test, y_test),
    verbose=1
)
timeB = time.time()
print(f'训练耗时：{int(timeB-timeA)}秒')

# ===================== 8. 模型评估 =====================
y_pred = (model.predict(x_test) >= 0.5).astype(int)
acc = metrics.accuracy_score(y_test, y_pred)
print(f'测试集准确率：{acc:.4f}')
print('分类报告：')
print(metrics.classification_report(y_test, y_pred, zero_division=0))  # 解决警告

# ===================== 9. 保存模型 =====================
if not os.path.exists('../tmp'):
    os.makedirs('../tmp')

# 保存词汇表
sentiment_dicts = dict(zip(dicts.index, dicts['id']))
with open('../tmp/sentiment_dicts.pkl', 'wb') as f:
    pickle.dump(sentiment_dicts, f)

# 保存模型
model.save('../tmp/sentiment_lstm.h5')  # 保持文件名不变，兼容nlp_router.py
print("✅ 模型+词汇表已保存到../tmp/")