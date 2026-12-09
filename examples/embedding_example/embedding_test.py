import torch
from transformers import AutoModel, AutoTokenizer # 文本模型
from PIL import Image # 图像处理
from torchvision import transforms # 图像预处理
import faiss # 向量检索库
import time
import os

# --- 1. 加载模型 ---
# 文本 Embedding 模型
text_model_name = "uer/sbert-base-chinese-nli" # 举例，实际可替换为MTEB榜单上选择的模型
tokenizer = AutoTokenizer.from_pretrained(text_model_name)
text_model = AutoModel.from_pretrained(text_model_name)
text_model.eval() # 设置为评估模式

# 图像 Embedding 模型 (使用一个预训练的ResNet作为特征提取器)
# 注意： torchvision.models.resnet50() 默认是分类头，需要去掉
# 这里使用一个简单的Wrapper来获取特征
class ImageFeatureExtractor(torch.nn.Module):
    def __init__(self, model_name="resnet50"):
        super().__init__()
        self.model = torch.hub.load('pytorch/vision:v0.10.0', model_name, pretrained=True)
        # 移除分类层
        self.model = torch.nn.Sequential(*(list(self.model.children())[:-1]))
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def forward(self, img_path):
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img).unsqueeze(0) # 添加 batch 维度
        with torch.no_grad():
            features = self.model(img)
        return features.squeeze().numpy() # 转换为 numpy 数组

image_extractor = ImageFeatureExtractor()


# --- 2. 构建知识库 Embedding 索引 ---
knowledge_base_docs = [
    {"id": "doc1", "content": "苹果公司的最新手机是 iPhone 15 Pro Max，搭载A17芯片，具备灵动岛功能。"},
    {"id": "doc2", "content": "华为Mate 60 Pro手机采用麒麟芯片，支持卫星通话功能，屏幕显示效果出色。"},
    # ... 其他文档
]

knowledge_base_images = [
    {"id": "img1", "path": "path/to/apple_phone.jpg", "caption": "iPhone 15 Pro Max"},
    {"id": "img2", "path": "path/to/huawei_phone.jpg", "caption": "华为 Mate 60 Pro"},
    # ... 其他图片
]

# 文本Embedding
doc_embeddings = []
doc_ids = []
print("Generating text embeddings for knowledge base...")
for doc in knowledge_base_docs:
    inputs = tokenizer(doc["content"], return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        # SBERT通常使用mean pooling
        token_embeddings = text_model(**inputs).last_hidden_state
        attention_mask = inputs['attention_mask']
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        sentence_embedding = sum_embeddings / sum_mask
        
    doc_embeddings.append(sentence_embedding.squeeze().numpy())
    doc_ids.append(doc["id"])

# 图像Embedding (可选，如果知识库包含图片且需要按图检索)
img_embeddings = []
img_ids = []
print("Generating image embeddings for knowledge base...")
for img in knowledge_base_images:
    # 假设图片在本地路径
    if os.path.exists(img["path"]):
        img_features = image_extractor(img["path"])
        img_embeddings.append(img_features)
        img_ids.append(img["id"])
    else:
        print(f"Warning: Image file not found at {img['path']}")

# 创建FAISS索引 (文本)
text_embedding_dim = doc_embeddings[0].shape[0]
faiss_text_index = faiss.IndexFlatIP(text_embedding_dim) # IP for Inner Product / Cosine Similarity
faiss_text_index.add(torch.tensor(doc_embeddings).float().numpy()) # FAISS需要numpy数组

# (可选) 创建FAISS索引 (图像)
if img_embeddings:
    img_embedding_dim = img_embeddings[0].shape[0]
    faiss_image_index = faiss.IndexFlatIP(img_embedding_dim)
    faiss_image_index.add(torch.tensor(img_embeddings).float().numpy())

print("Knowledge base indexing complete.")

# --- 3. 定义评估函数 ---
def evaluate_retrieval(test_queries, faiss_index, id_map, k=5):
    total_recall = 0
    total_mrr = 0 # Mean Reciprocal Rank
    total_queries = len(test_queries)
    
    response_times = []

    for query_data in test_queries:
        query_text = query_data["query"]
        relevant_ids = set(query_data.get("relevant_docs", [])) # 或者 relevant_imgs
        
        start_time = time.time()
        
        # 生成查询Embedding
        query_inputs = tokenizer(query_text, return_tensors="pt", max_length=512, truncation=True)
        with torch.no_grad():
            query_token_embeddings = text_model(**query_inputs).last_hidden_state
            query_attention_mask = query_inputs['attention_mask']
            query_input_mask_expanded = query_attention_mask.unsqueeze(-1).expand(query_token_embeddings.size()).float()
            query_sum_embeddings = torch.sum(query_token_embeddings * query_input_mask_expanded, 1)
            query_sum_mask = torch.clamp(query_input_mask_expanded.sum(1), min=1e-9)
            query_embedding = query_sum_embeddings / query_sum_mask
        
        # 检索
        D, I = faiss_index.search(query_embedding.numpy(), k) # D是距离，I是索引
        retrieved_ids = [id_map[idx] for idx in I[0]] # 将FAISS索引映射回原始ID

        end_time = time.time()
        response_times.append(end_time - start_time)

        # 计算召回率
        recalled_count = len(relevant_ids.intersection(set(retrieved_ids)))
        if len(relevant_ids) > 0:
            total_recall += recalled_count / len(relevant_ids)
        
        # 计算MRR
        mrr_rank = 0
        for rank, retrieved_id in enumerate(retrieved_ids):
            if retrieved_id in relevant_ids:
                mrr_rank = 1 / (rank + 1)
                break
        total_mrr += mrr_rank

    avg_recall = total_recall / total_queries
    avg_mrr = total_mrr / total_queries
    avg_response_time = sum(response_times) / total_queries
    
    return avg_recall, avg_mrr, avg_response_time, response_times

# --- 4. 运行评估 ---
# 示例测试问题 (需要你自己替换为真实标注数据)
test_queries_data = [
    {"query": "苹果手机最新的型号是什么？", "relevant_docs": ["doc1"]},
    {"query": "华为Mate 60有什么特色功能？", "relevant_docs": ["doc2"]},
    # ... 更多测试问题
]

id_to_doc_map = {i: doc_id for i, doc_id in enumerate(doc_ids)}

print("\n--- Running Text Retrieval Evaluation ---")
recall_text, mrr_text, avg_time_text, all_times_text = evaluate_retrieval(
    test_queries_data, faiss_text_index, id_to_doc_map, k=5 # Top-K 检索
)

print(f"平均召回率 (文本): {recall_text:.4f}")
print(f"平均 MRR (文本): {mrr_text:.4f}")
print(f"平均响应时间 (文本): {avg_time_text:.4f} 秒")
# 检查是否满足6秒要求
if avg_time_text <= 6:
    print("响应时间满足要求！")
else:
    print("响应时间超出要求，需要优化！")

# 可以进一步分析响应时间的分布，例如95分位、99分位，看最差情况是否也能接受。
percentile_95 = torch.quantile(torch.tensor(all_times_text), 0.95).item()
print(f"95% 响应时间 (文本): {percentile_95:.4f} 秒")


# --- (可选) 图像检索评估 ---
# 如果你的系统需要根据图像进行检索，可以类似地进行评估
# test_image_queries_data = [
#     {"query": "展示一张苹果手机的图片", "relevant_imgs": ["img1"]},
# ]
# if img_embeddings:
#     id_to_img_map = {i: img_id for i, img_id in enumerate(img_ids)}
#     print("\n--- Running Image Retrieval Evaluation ---")
#     # 注意：这里需要一个函数将文本查询映射到图像查询的语义空间，或直接使用图像查询
#     # 简单起见，这里假设query_embedding是直接从图像描述或图像本身生成
#     # 实际需要更复杂的多模态检索逻辑
#     # recall_img, mrr_img, avg_time_img = evaluate_image_retrieval(...)