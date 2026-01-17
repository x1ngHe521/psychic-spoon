# ================= 环境基础设置 =================
import os
import re
import io
import time
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# 关闭无关优化，保证训练稳定性
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_ENABLE_CUDNN_NATIVE_ALLOCATOR'] = '0'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ================= 1. 数据读取与预处理（仅读取，不修改你的数据） =================
def preprocess_sentence(s, is_chinese=False):
    """仅做基础预处理，不修改原数据内容"""
    s = s.strip()
    # 英文预处理：标点空格分离、小写
    if not is_chinese:
        s = re.sub(r"([?.!,])", r" \1 ", s)
        s = re.sub(r"\s+", " ", s).lower()
    # 中文预处理：仅字符级拆分（不修改文字内容）
    else:
        s = " ".join(list(s))
    # 统一添加起止标记
    return "<start> " + s + " <end>"

def load_dataset(path):
    """读取你的en-ch.txt，按\t分割英中对，不修改原数据"""
    lines = io.open(path, encoding="utf-8").read().strip().split("\n")
    pairs = []
    for l in lines:
        if "\t" not in l:
            continue  # 跳过格式错误行，不修改原数据
        en, zh = l.split("\t", 1)  # 仅分割一次，避免中文含\t
        # 仅做基础预处理，保留原数据语义
        pairs.append([preprocess_sentence(en), preprocess_sentence(zh, is_chinese=True)])
    # 仅打乱顺序，不修改内容
    random.shuffle(pairs)
    inp_texts = [p[0] for p in pairs]
    targ_texts = [p[1] for p in pairs]
    return inp_texts, targ_texts

# ================= 2. 核心配置（仅需修改这里的路径） =================
# ********** 请修改为你的en-ch.txt实际路径 **********
path = "../data/en-ch.txt"  # 例如："../data/en-ch.txt" 或 "D:/data/en-ch.txt"
# 训练参数（适配短句数据，无需修改）
BATCH_SIZE = 32
EMBEDDING_DIM = 256
UNITS = 512
EPOCHS = 50
MAX_SEQ_LEN = 10  # 适配你的短句数据

# ================= 3. 数据加载与Tokenizer =================
# 加载数据（仅读取，不修改）
inp_texts, targ_texts = load_dataset(path)

# Tokenizer（带OOV，适配未登录词）
def tokenize(texts):
    tokenizer = tf.keras.preprocessing.text.Tokenizer(filters="", oov_token="<unk>")
    tokenizer.fit_on_texts(texts)
    seq = tokenizer.texts_to_sequences(texts)
    # 统一padding到固定长度，适配短句
    seq = tf.keras.preprocessing.sequence.pad_sequences(
        seq, maxlen=MAX_SEQ_LEN, padding="post", dtype=np.int32  # 显式指定int32
    )
    return seq, tokenizer

# 生成序列和Tokenizer
input_tensor, inp_lang = tokenize(inp_texts)
target_tensor, targ_lang = tokenize(targ_texts)

# 拆分训练/验证集（10%验证，不修改数据内容）
input_train, input_val, target_train, target_val = train_test_split(
    input_tensor, target_tensor, test_size=0.1, random_state=42
)

# 构建TF数据集（移除cache()，解决警告）
BUFFER_SIZE = len(input_train)
train_dataset = tf.data.Dataset.from_tensor_slices((input_train, target_train))
train_dataset = train_dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices((input_val, target_val))
val_dataset = val_dataset.batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

# ================= 4. 模型定义（修复核心维度错误） =================
class Encoder(tf.keras.Model):
    def __init__(self, vocab_size, embed_dim, units):
        super().__init__()
        self.units = units
        self.embedding = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.dropout = tf.keras.layers.Dropout(0.3)
        # 双向GRU，修复cuDNN兼容问题（去掉recurrent_dropout，用普通dropout）
        self.bi_gru = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(units, return_sequences=True, return_state=True, dropout=0.1)
        )

    def call(self, x, hidden):
        x = self.embedding(x)
        x = self.dropout(x)
        out, forward_h, backward_h = self.bi_gru(x, initial_state=hidden)
        # 合并双向状态
        hidden = tf.concat([forward_h, backward_h], axis=-1)
        return out, hidden

    def initialize_hidden_state(self, batch_size):
        # 双向GRU初始状态
        return [tf.zeros((batch_size, self.units)), tf.zeros((batch_size, self.units))]

class BahdanauAttention(tf.keras.layers.Layer):
    """适配短句的注意力机制"""
    def __init__(self, units):
        super().__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)
        self.dropout = tf.keras.layers.Dropout(0.2)

    def call(self, query, values):
        query = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W1(values) + self.W2(query)))
        attn_weights = tf.nn.softmax(score, axis=1)
        attn_weights = self.dropout(attn_weights)
        context = tf.reduce_sum(attn_weights * values, axis=1)
        return context, attn_weights

class Decoder(tf.keras.Model):
    def __init__(self, vocab_size, embed_dim, units):
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.dropout = tf.keras.layers.Dropout(0.3)
        # 核心修复：添加return_sequences=True，让GRU输出3维张量
        self.gru = tf.keras.layers.GRU(units*2, return_sequences=True, return_state=True, dropout=0.1)
        self.attention = BahdanauAttention(units)
        self.fc1 = tf.keras.layers.Dense(units*2, activation="relu")
        self.fc2 = tf.keras.layers.Dense(vocab_size)

    def call(self, x, hidden, enc_out):
        # 注意力计算
        context, attn_weights = self.attention(hidden, enc_out)
        # Embedding + 上下文拼接
        x = self.embedding(x)
        x = tf.concat([tf.expand_dims(context, 1), x], axis=-1)
        # GRU计算（现在out是3维：(batch, 1, 2*units)）
        out, state = self.gru(x)
        # 修复索引越界：确认shape存在后再reshape
        out = tf.reshape(out, (-1, out.shape[-1]))  # 改用-1（最后一维），更鲁棒
        # 输出层
        out = self.fc1(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out, state, attn_weights

# 初始化模型
vocab_inp_size = len(inp_lang.word_index) + 1
vocab_tar_size = len(targ_lang.word_index) + 1
encoder = Encoder(vocab_inp_size, EMBEDDING_DIM, UNITS)
decoder = Decoder(vocab_tar_size, EMBEDDING_DIM, UNITS)

# ================= 5. 训练配置（梯度裁剪+鲁棒Loss） =================
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005, clipnorm=1.0)
loss_obj = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

def loss_fn(real, pred):
    """鲁棒Loss计算，避免除以0"""
    mask = tf.cast(tf.not_equal(real, 0), tf.float32)
    loss = loss_obj(real, pred) * mask
    mask_sum = tf.reduce_sum(mask)
    return tf.cond(
        mask_sum > 0,
        lambda: tf.reduce_sum(loss) / mask_sum,
        lambda: tf.constant(0.0)
    )

# Scheduled Sampling（适配短句训练）
def scheduled_sampling_prob(epoch, total_epochs):
    return max(0.3, 1.0 - (epoch / total_epochs))

@tf.function
def train_step(inp, targ, epoch):
    loss = 0.0
    batch_size = inp.shape[0]
    hidden = encoder.initialize_hidden_state(batch_size)

    with tf.GradientTape() as tape:
        enc_out, enc_hidden = encoder(inp, hidden)
        dec_hidden = enc_hidden
        # 显式指定int32，确保初始类型一致
        dec_input = tf.expand_dims(tf.cast([targ_lang.word_index["<start>"]] * batch_size, tf.int32), 1)
        
        # 动态调整教师强制概率
        teacher_prob = scheduled_sampling_prob(epoch, EPOCHS)

        for t in range(1, targ.shape[1]):
            preds, dec_hidden, _ = decoder(dec_input, dec_hidden, enc_out)
            loss += loss_fn(targ[:, t], preds)
            # 随机选择真实值/预测值作为输入
            if tf.random.uniform(()) < teacher_prob:
                # 教师强制分支：保持int32
                dec_input = tf.expand_dims(targ[:, t], 1)
            else:
                # 核心修复：将预测值转换为int32，匹配类型
                pred_idx = tf.cast(tf.argmax(preds, axis=1), tf.int32)
                dec_input = tf.expand_dims(pred_idx, 1)

    # 梯度更新
    variables = encoder.trainable_variables + decoder.trainable_variables
    grads = tape.gradient(loss, variables)
    optimizer.apply_gradients(zip(grads, variables))
    return loss / tf.cast(targ.shape[1], tf.float32)

# ================= 6. 开始训练（自动保存最佳模型） =================
# 创建模型保存目录
os.makedirs("./best_model", exist_ok=True)
best_val_loss = float('inf')

print("开始训练...")
for epoch in range(EPOCHS):
    start = time.time()
    total_train_loss = 0.0
    total_val_loss = 0.0

    # 训练轮
    for batch, (inp, targ) in enumerate(train_dataset):
        batch_loss = train_step(inp, targ, epoch)
        total_train_loss += batch_loss
    avg_train_loss = total_train_loss / (batch + 1)

    # 验证轮（纯教师强制）
    for batch, (inp, targ) in enumerate(val_dataset):
        batch_size = inp.shape[0]
        hidden = encoder.initialize_hidden_state(batch_size)
        enc_out, enc_hidden = encoder(inp, hidden)
        dec_hidden = enc_hidden
        # 显式指定int32
        dec_input = tf.expand_dims(tf.cast([targ_lang.word_index["<start>"]] * batch_size, tf.int32), 1)
        val_loss = 0.0

        for t in range(1, targ.shape[1]):
            preds, dec_hidden, _ = decoder(dec_input, dec_hidden, enc_out)
            val_loss += loss_fn(targ[:, t], preds)
            dec_input = tf.expand_dims(targ[:, t], 1)
        total_val_loss += val_loss / tf.cast(targ.shape[1], tf.float32)
    avg_val_loss = total_val_loss / (batch + 1)

    # 保存最佳模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        encoder.save_weights("./best_model/encoder_best.weights.h5")
        decoder.save_weights("./best_model/decoder_best.weights.h5")
        save_flag = "[保存最佳模型]"
    else:
        save_flag = ""

    # 打印训练日志
    print(f"Epoch {epoch+1:2d}/{EPOCHS} | 训练Loss: {avg_train_loss:.4f} | 验证Loss: {avg_val_loss:.4f} | 耗时: {time.time()-start:.2f}s {save_flag}")

# ================= 7. 推理函数（束搜索，直接可用） =================
def translate(sentence: str) -> str:
    """
    翻译函数：输入英文句子，输出中文翻译
    参数：sentence - 英文句子（如 "i am sick ."）
    返回：中文翻译结果
    """
    # 加载最佳模型权重
    encoder.load_weights("./best_model/encoder_best.weights.h5")
    decoder.load_weights("./best_model/decoder_best.weights.h5")

    # 预处理输入句子
    s = preprocess_sentence(sentence)
    inputs = [inp_lang.word_index.get(w, inp_lang.word_index["<unk>"]) for w in s.split()]
    inputs = tf.keras.preprocessing.sequence.pad_sequences(
        [inputs], maxlen=MAX_SEQ_LEN, padding="post", dtype=np.int32
    )
    inputs = tf.convert_to_tensor(inputs)

    # Encoder编码
    hidden = encoder.initialize_hidden_state(1)
    enc_out, enc_hidden = encoder(inputs, hidden)

    # 束搜索解码（适配短句）
    beam_width = 2
    start_token = targ_lang.word_index["<start>"]
    beams = [([start_token], enc_hidden, 0.0)]

    for _ in range(MAX_SEQ_LEN):
        new_beams = []
        for seq, hidden, score in beams:
            if seq[-1] == targ_lang.word_index.get("<end>", -1):
                new_beams.append((seq, hidden, score))
                continue
            # 显式转换为int32
            dec_input = tf.expand_dims(tf.cast([seq[-1]], tf.int32), 0)
            preds, new_hidden, _ = decoder(dec_input, hidden, enc_out)
            probs = tf.nn.softmax(preds[0]).numpy()
            top_k_idx = np.argsort(probs)[-beam_width:]
            for idx in top_k_idx:
                new_seq = seq + [idx]
                new_score = score + np.log(probs[idx] + 1e-10)
                new_beams.append((new_seq, new_hidden, new_score))
        new_beams.sort(key=lambda x: x[2], reverse=True)
        beams = new_beams[:beam_width]
        if all(seq[-1] == targ_lang.word_index.get("<end>", -1) for seq, _, _ in beams):
            break

    # 转换为中文
    best_seq = max(beams, key=lambda x: x[2])[0]
    result = []
    for idx in best_seq[1:]:
        word = targ_lang.index_word.get(idx, "")
        if word == "<end>":
            break
        result.append(word)
    return "".join(result)

# ================= 8. 测试示例（训练完成后自动运行） =================
if __name__ == "__main__":
    print("\n训练完成！测试翻译效果：")
    test_sentences = [
        "i am sick .",
        "why not ?",
        "call home !",
        "i understand you ."
    ]
    for sent in test_sentences:
        trans_result = translate(sent)
        print(f"{sent:20s} → {trans_result}")