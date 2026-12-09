import os
from langchain_huggingface import HuggingFaceEmbeddings # 使用新的导入
from langchain_chroma import Chroma # 使用新的导入
from langchain_core.documents import Document # 如果需要手动创建文档用于测试

# --- 1. 初始化嵌入模型 (与之前相同) ---
def initialize_embedding_model():
    print("\n--- 初始化嵌入模型 ---")
    model_name = "BAAI/bge-small-zh-v1.5"
    # 自动检测：有 NVIDIA GPU 用 cuda，否则退回 cpu（首次跑通推荐 cpu，避免环境问题）
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    except ImportError:
        device = 'cpu'
    model_kwargs = {'device': device}
    encode_kwargs = {'normalize_embeddings': True}
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
        print(f"HuggingFace 嵌入模型 '{model_name}' 初始化成功。")
        return embeddings
    except Exception as e:
        print(f"初始化嵌入模型时出错: {e}")
        return None

# --- 2. 加载已持久化的 Chroma 数据库 ---
def load_chroma_vector_store(embedding_model, persist_directory="./my_chroma_data"):
    if not embedding_model:
        print("嵌入模型未初始化，无法加载 Chroma 数据库。")
        return None
    if not os.path.exists(persist_directory) or not os.listdir(persist_directory): # 检查目录是否存在且不为空
        print(f"持久化目录 '{persist_directory}' 不存在或为空，无法加载。")
        print("请先运行创建数据库的脚本。")
        return None

    print(f"\n--- 从 '{persist_directory}' 加载已存在的 Chroma 数据库 ---")
    try:
        vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
            collection_name="my_knowledge_base" # 确保与创建时一致
        )
        print("Chroma 数据库加载成功。")
        return vector_store
    except Exception as e:
        print(f"加载 Chroma 数据库时出错: {e}")
        return None

# --- 3. 从 VectorStore 创建和使用 Retriever ---
def use_retriever_from_vector_store(vector_store_instance):
    if not vector_store_instance:
        print("向量数据库实例未提供，无法创建 Retriever。")
        return

    print("\n--- 从 VectorStore 创建 Retriever ---")

    # 3.1 基本的相似性搜索 Retriever
    # .as_retriever() 是最常用的方法
    # search_kwargs 可以用来配置底层的搜索行为，如 k (返回数量) 和 filter
    retriever_simple = vector_store_instance.as_retriever(
        search_kwargs={"k": 2} # 默认检索2个最相关的文档
    )
    print("已创建基本的相似性搜索 Retriever (k=2)。")

    query1 = "LangChain的价值主张是什么？"
    print(f"\n使用 Retriever 检索查询: '{query1}'")
    # Retriever 使用 .invoke() 方法 (LCEL 标准)
    # 或者旧版的 .get_relevant_documents()
    retrieved_docs1 = retriever_simple.invoke(query1)
    print(f"为查询 '{query1}' 检索到 {len(retrieved_docs1)} 个文档:")
    for i, doc in enumerate(retrieved_docs1):
        print(f"  文档 {i+1} (来自: {doc.metadata.get('source', 'N/A')}): '{doc.page_content[:100]}...'")

    # 3.2 Retriever with Metadata Filtering
    retriever_filtered = vector_store_instance.as_retriever(
        search_kwargs={
            "k": 1,
            "filter": {"category": "llm_provider"} # 只检索 category 为 'llm_provider' 的文档
        }
    )
    print("\n已创建带元数据过滤的 Retriever (k=1, category='llm_provider')。")

    query2 = "DeepSeek公司是做什么的？" # 这个查询更可能匹配 'llm_provider' 类别
    print(f"\n使用过滤 Retriever 检索查询: '{query2}'")
    retrieved_docs2 = retriever_filtered.invoke(query2)
    print(f"为查询 '{query2}' (过滤后) 检索到 {len(retrieved_docs2)} 个文档:")
    for i, doc in enumerate(retrieved_docs2):
        print(f"  文档 {i+1} (元数据: {doc.metadata}): '{doc.page_content[:100]}...'")


    # 3.3 Retriever with MMR (Maximal Marginal Relevance) for diversity
    # MMR 尝试在与查询相关的同时，最大化结果集的多样性。
    # 这需要向量数据库支持 MMR 搜索。Chroma 支持它。
    retriever_mmr = vector_store_instance.as_retriever(
        search_type="mmr", # 指定搜索类型为 MMR
        search_kwargs={
            "k": 3,             # 获取的文档总数
            "fetch_k": 10,      # MMR 算法从多少个初始最相似的文档中选择 (应 >= k)
            "lambda_mult": 0.5  # 控制多样性与相关性的平衡 (0-1之间，0.5是平衡，接近1更看重相关性，接近0更看重多样性)
        }
    )
    print("\n已创建带 MMR 的 Retriever (k=3, fetch_k=10, lambda_mult=0.5)。")
    query3 = "LangChain有什么用？" # 一个比较泛的问题
    print(f"\n使用 MMR Retriever 检索查询: '{query3}'")
    retrieved_docs3 = retriever_mmr.invoke(query3)
    print(f"为查询 '{query3}' (MMR) 检索到 {len(retrieved_docs3)} 个文档:")
    for i, doc in enumerate(retrieved_docs3):
        print(f"  文档 {i+1} (元数据: {doc.metadata}): '{doc.page_content[:100]}...'")

    # 3.4 Retriever with Similarity Score Threshold
    # 只返回相似度得分达到一定阈值的文档。
    # 注意：得分的含义和阈值的设置取决于向量数据库和相似度度量。
    # Chroma 返回的 score 是"距离"，越小越相似；LangChain 会把它换算成 0~1 的"相关度分数"，
    # 分数越大越相似（1 表示完全一致）。所以阈值 0.3 相当宽松，想要严格过滤可以调到 0.7+。
    try:
        retriever_score_thresh = vector_store_instance.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": 3,
                "score_threshold": 0.3
            }
        )
        print(f"\n已创建带相似度得分阈值的 Retriever (k=3, score_threshold=0.3，具体效果依赖 Chroma 配置)。")
        query4 = "介绍一下文本分割"
        print(f"\n使用得分阈值 Retriever 检索查询: '{query4}'")
        retrieved_docs4 = retriever_score_thresh.invoke(query4)
        print(f"为查询 '{query4}' (得分阈值) 检索到 {len(retrieved_docs4)} 个文档:")
        for i, doc in enumerate(retrieved_docs4):
            print(f"  文档 {i+1} (元数据: {doc.metadata}): '{doc.page_content[:100]}...'")
    except Exception as e:
        print(f"创建或使用得分阈值 Retriever 时出错 (这可能表示 Chroma 的 LangChain 包装器对该 search_type 的支持有限或配置不当): {e}")


if __name__ == '__main__':
    # 1. 初始化嵌入模型
    embeddings = initialize_embedding_model()

    if embeddings:
        # 2. 加载向量数据库
        # 确保你的 "./my_chroma_data" 目录存在并且包含之前创建的数据
        # 如果是第一次运行，你需要先运行创建和填充数据库的脚本
        chroma_vector_store = load_chroma_vector_store(embeddings, persist_directory="./my_chroma_data")

        if chroma_vector_store:
            # 3. 使用 Retriever
            use_retriever_from_vector_store(chroma_vector_store)
            print("\nRetriever 演示完成。")
            # 下一步就是将这些 Retriever 集成到 RAG 链中，与 LLM 结合起来！
        else:
            print("未能加载向量数据库，无法继续进行 Retriever 演示。")
    else:
        print("嵌入模型初始化失败，无法继续。")