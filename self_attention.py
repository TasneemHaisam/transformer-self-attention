import torch
import torch.nn.functional as F
import math

# Sentence
sentence = "What are the symptoms of diabetes?"

# Simple tokenization
tokens = sentence.lower().replace("?", " ?").split()
print("Tokens:", tokens)

# Number of tokens
seq_len = len(tokens)

# Embedding dimension
d_model = 4

# Create random embeddings for each token
# In a real Transformer, these embeddings are learned during training
torch.manual_seed(42)
X = torch.randn(seq_len, d_model)

print("\nInput Embeddings:")
print(X)

# Weight matrices for Query, Key, and Value
# In a real Transformer, these matrices are learned parameters
W_Q = torch.randn(d_model, d_model)
W_K = torch.randn(d_model, d_model)
W_V = torch.randn(d_model, d_model)

# Compute Query, Key, and Value
Q = X @ W_Q
K = X @ W_K
V = X @ W_V

print("\nQuery Matrix Q:")
print(Q)

print("\nKey Matrix K:")
print(K)

print("\nValue Matrix V:")
print(V)

# Compute attention scores
# Formula: Attention Scores = QK^T / sqrt(d_k)
d_k = K.shape[-1]
attention_scores = (Q @ K.T) / math.sqrt(d_k)

print("\nAttention Scores:")
print(attention_scores)

# Apply softmax to get attention weights
attention_weights = F.softmax(attention_scores, dim=-1)

print("\nAttention Weights after Softmax:")
print(attention_weights)

# Compute final self-attention output
# Formula: Attention Output = Attention Weights × V
attention_output = attention_weights @ V

print("\nSelf-Attention Output:")
print(attention_output)
