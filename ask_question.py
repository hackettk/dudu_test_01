import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# 从 .env 文件加载环境变量
load_dotenv()

# 从环境变量中读取硅基流动的配置
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL")

if not SILICONFLOW_API_KEY or not SILICONFLOW_BASE_URL:
    raise ValueError("请确保 .env 文件中已配置 SILICONFLOW_API_KEY 和 SILICONFLOW_BASE_URL")

def answer_question(question: str, db_path: str = "faiss_index"):
    """
    接收一个问题，从本地知识库检索信息并通过大语言模型生成答案。

    :param question: 用户提出的问题
    :param db_path: 本地向量数据库的路径
    :return: 大语言模型生成的答案
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"知识库路径 '{db_path}' 不存在。请先运行 build_knowledge_base.py。")

    print("1. 加载本地知识库...")
    # 初始化 bge-m3 embedding 模型
    embeddings = OpenAIEmbeddings(model="BAAI/bge-m3", api_key=SILICONFLOW_API_KEY, base_url=SILICONFLOW_BASE_URL)

    # 从本地加载 FAISS 数据库
    vectorstore = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)

    # 创建检索器，用于从向量库中搜索相关文档
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})  # 检索最相关的4个文本块
    print("知识库加载完毕。")

    print("2. 构建 RAG Chain...")
    # 定义 Prompt 模板
    template = """
    你是一个智能问答助手。请根据以下提供的上下文信息来回答问题。
    如果你在上下文中找不到答案，就明确说“根据提供的资料，我无法回答这个问题”，请不要编造答案。

    上下文:
    {context}

    问题:
    {question}

    回答:
    """
    prompt = ChatPromptTemplate.from_template(template)

    # 初始化大语言模型
    llm = ChatOpenAI(model_name="deepseek-ai/DeepSeek-V3",api_key=SILICONFLOW_API_KEY, base_url=SILICONFLOW_BASE_URL, temperature=0)

    # 使用 LangChain Expression Language (LCEL) 定义 RAG Chain
    rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    # 调用 RAG Chain 并返回结果
    print("RAG Chain 构建完毕，正在生成答案...")
    answer = rag_chain.invoke(question)

    return answer


if __name__ == '__main__':
    # 示例问题: URL页面相关的问题
    user_question = "我们有哪些硬件产品?"

    # 获取AI的回答
    final_answer = answer_question(user_question)

    print("\n" + "=" * 50)
    print(f"用户问题: {user_question}")
    print(f"AI 回答: {final_answer}")
    print("=" * 50)