import sys
import os
import logging

# 配置日志（方便查看本地模型处理/豆包调用过程）
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 修复路径拼接（确保能找到本地模型和豆包API）
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from flask import Flask, render_template, request, jsonify

# ===================== 1. 本地模型导入（核心预处理模块） =====================
try:
    from nlp_deeplearn.code.nlp_router import (
        text_classify,  # 本地文本分类模型
        sentiment_analyse,  # 本地情感分析模型
        translate_text,  # 本地机器翻译模型
        init_all_models  # 关键：导入模型初始化函数
    )
    # 核心修复：启动时初始化所有模型（只执行一次）
    logging.info("🚀 开始初始化本地NLP模型...")
    init_all_models()
    logging.info("✅ 本地NLP模型导入并初始化成功")
except ImportError as e:
    logging.error(f"⚠️ 本地NLP模型导入失败：{e}，将使用默认值降级处理")
    # 本地模型降级函数（确保流程不中断）
    def text_classify(text, return_confidence=True):
        return ("未知类别", 0.0) if return_confidence else "未知类别"
    
    def sentiment_analyse(text, return_confidence=True):
        return ("中性", 0.0) if return_confidence else "中性"
    
    def translate_text(text, return_confidence=True):
        return (text, 0.0) if return_confidence else text

# ===================== 2. 豆包API导入 =====================
try:
    from doubao.doubao_api import ask_doubao
    logging.info("✅ 豆包API导入成功")
except ImportError as e:
    logging.error(f"⚠️ 豆包API导入失败：{e}，将使用默认回复")
    # 豆包API降级函数
    def ask_doubao(prompt):
        return f"已完成本地模型分析，但豆包服务暂不可用。分析结果：{prompt[:100]}..."

# ===================== 3. Flask应用初始化 =====================
app = Flask(__name__)

# 首页路由（返回前端聊天页面）
@app.route("/")
def index():
    try:
        return render_template("index.html")
    except Exception as e:
        logging.error(f"页面加载失败：{e}")
        return "聊天页面加载失败，请检查templates/index.html是否存在", 500

# ===================== 4. 核心回复路由（本地模型→豆包→返回） =====================
@app.route('/message', methods=['POST'])
def reply():
    # 步骤1：安全获取用户输入
    req_msg = request.form.get('msg', '').strip()
    if not req_msg:
        return jsonify({
            'text': '我们来聊聊天吧～',
            'confidence_info': {
                '文本分类': '无', 
                '分类置信度': float(0.0),  # 修复：转原生float
                '情感倾向': '无', 
                '情感置信度': float(0.0),
                '翻译结果': '无', 
                '翻译可信度': float(0.0)
            }
        })
    logging.info(f"📥 收到用户输入：{req_msg}")

    try:
        # ===================== 核心步骤：本地模型预处理 =====================
        logging.info("🔧 开始本地模型预处理...")
        
        # 1. 本地文本分类（带置信度）
        category, cls_conf = text_classify(req_msg, return_confidence=True)
        logging.info(f"   - 本地分类结果：{category}（置信度：{cls_conf:.4f}）")
        
        # 2. 本地情感分析（带置信度）
        sentiment, sent_conf = sentiment_analyse(req_msg, return_confidence=True)
        logging.info(f"   - 本地情感结果：{sentiment}（置信度：{sent_conf:.4f}）")
        
        # 3. 本地机器翻译（带置信度）
        trans_text, trans_conf = translate_text(req_msg, return_confidence=True)
        logging.info(f"   - 本地翻译结果：{trans_text}（可信度：{trans_conf:.4f}）")

        # ===================== 构造Prompt（携带本地模型处理结果） =====================
        prompt = f"""
# 用户输入及本地模型分析结果
1. 用户原始输入：{req_msg}
2. 本地文本分类结果：{category}（置信度：{cls_conf:.4f}）
3. 本地情感倾向分析：{sentiment}（置信度：{sent_conf:.4f}）
4. 本地中英翻译结果：{trans_text}（翻译可信度：{trans_conf:.4f}）

# 回复要求
1. 必须结合本地模型的分析结果回复，语气贴合用户的{sentiment}情感（置信度{sent_conf:.4f}）；
2. 内容优先匹配{category}类别，避免偏离话题；
3. 回答自然、口语化，不要暴露“本地模型”“置信度”等技术术语；
4. 如果分类/情感置信度<0.5，适当引导用户明确话题。
"""
        logging.info("📤 构造Prompt完成，调用豆包API...")

        # ===================== 调用豆包API（传入预处理后的Prompt） =====================
        res_msg = ask_doubao(prompt.strip())
        # 豆包回复兜底（避免空回复）
        if not res_msg.strip():
            res_msg = f"你聊的{category}话题还挺有意思的～😜"
        logging.info(f"✅ 豆包回复获取成功：{res_msg[:50]}...")

        # ===================== 返回最终结果（核心修复：JSON序列化） =====================
        return jsonify({
            'text': res_msg,  # 豆包最终回复
            'confidence_info': {  # 本地模型处理的置信度信息
                '文本分类': category,
                '分类置信度': round(float(cls_conf), 4),  # 关键修复：转原生float再保留4位
                '情感倾向': sentiment,
                '情感置信度': round(float(sent_conf), 4), # 关键修复：NumPy float → Python float
                '翻译结果': trans_text,
                '翻译可信度': round(float(trans_conf), 4) # 关键修复
            }
        })

    except Exception as e:
        # 全局异常捕获（确保服务不崩溃）
        error_msg = f"处理流程出错：{str(e)[:100]}"
        logging.error(f"❌ {error_msg}")
        return jsonify({
            'text': f'抱歉，处理你的消息时出了点小问题：{error_msg}，请重试～',
            'confidence_info': {
                '文本分类': '未知', 
                '分类置信度': float(0.0),  # 修复：转原生float
                '情感倾向': '未知', 
                '情感置信度': float(0.0),
                '翻译结果': '无', 
                '翻译可信度': float(0.0)
            }
        })

# ===================== 启动服务 =====================
if __name__ == "__main__":
    logging.info("🚀 服务启动中...")
    app.run(
        host="127.0.0.1",    # SSH隧道用127.0.0.1即可，无需改0.0.0.0
        port=8811,           # 修复：端口改为8809，避免8808占用
        debug=True,          # 开发模式，上线改为False
        use_reloader=False   # 避免重复加载模型
    )