import os
os.environ['USER_AGENT'] = 'Test_01'
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# 从 .env 文件加载环境变量
load_dotenv()

# 从环境变量中读取硅基流动的配置
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")
SILICONFLOW_BASE_URL = os.getenv("SILICONFLOW_BASE_URL")

if not SILICONFLOW_API_KEY or not SILICONFLOW_BASE_URL:
    raise ValueError("请确保 .env 文件中已配置 SILICONFLOW_API_KEY 和 SILICONFLOW_BASE_URL")

def create_knowledge_base(url: str, db_path: str = "faiss_index"):
    """
    根据给定的 URL 创建并存储一个向量知识库。

    :param url: 目标网页的 URL
    :param db_path: 本地向量数据库的存储路径
    """
    print(f"1. 开始从 {url} 加载数据...")
    # 使用 WebBaseLoader 加载网页内容
    loader = WebBaseLoader(url)
    docs = loader.load()
    print("网页内容加载完毕。")

    # 使用 RecursiveCharacterTextSplitter 进行文本分割
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    splits = text_splitter.split_documents(docs)
    print(f"文本被分割成 {len(splits)} 个块 (Chunks)。")

    print("2. 开始构建知识库...")
    # 初始化 bge-m3 embedding 模型
    embeddings = OpenAIEmbeddings(model="BAAI/bge-m3",api_key=SILICONFLOW_API_KEY, base_url=SILICONFLOW_BASE_URL)

    # 使用 FAISS 创建向量数据库
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

    # 将数据库持久化到本地
    vectorstore.save_local(db_path)
    print(f"知识库构建完成并已保存至 '{db_path}' 目录。")

if __name__ == '__main__':
    # 示例 URL：嘟嘟巴士的硬件方案URL
    target_url = "https://www.dudubashi.com/scheme_hardware_plan"
    # 通过示例URL，创建向量数据库
    create_knowledge_base(target_url)