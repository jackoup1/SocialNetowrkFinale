import pandas as pd
import networkx as nx
import numpy as np

# =======================
# Machine Learning Models
# =======================
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# =======================
# Deep Learning (GCN)
# =======================
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


#============================================================
#STEP 1: Load Twitter Dataset
#=======================================================
def load_twitter_data(csv_path):
    """
    Loads the Twitter bot detection dataset from CSV.
    """
    df = pd.read_csv(csv_path)

    # ---- FIX DATA TYPES (CRITICAL) ----
    df['Follower Count'] = pd.to_numeric(df['Follower Count'], errors='coerce').fillna(0)
    df['Retweet Count'] = pd.to_numeric(df['Retweet Count'], errors='coerce').fillna(0)
    df['Mention Count'] = pd.to_numeric(df['Mention Count'], errors='coerce').fillna(0)

    # Verified sometimes comes as True/False or Yes/No
    df['Verified'] = df['Verified'].astype(int)

    df['Bot Label'] = df['Bot Label'].astype(int)

    print(f"Loaded dataset with {len(df)} users")
    return df


#============================================================
#STEP 2: Build Similarity-Based Graph
#=======================================================
def build_similarity_graph(df, follower_threshold=200):
    """
    Builds a proxy graph based on similarity.
    Users are connected if their follower counts are similar.
    """

    G = nx.Graph()

    # Add users as nodes
    for user_id in df['User ID']:
        G.add_node(user_id)

    # Create similarity edges
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if abs(df.iloc[i]['Follower Count'] - df.iloc[j]['Follower Count']) <= follower_threshold:
                G.add_edge(df.iloc[i]['User ID'], df.iloc[j]['User ID'])

    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


#============================================================
#STEP 3: Compute Graph Metrics
#=======================================================
def compute_graph_features(G):
    """
    Computes structural properties of each user in the graph.
    """

    print("Computing graph metrics...")

    degree = dict(G.degree())
    clustering = nx.clustering(G)
    deg_cent = nx.degree_centrality(G)
    betw = nx.betweenness_centrality(G)

    try:
        eigen = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        eigen = {n: 0 for n in G.nodes()}

    from networkx.algorithms.community import greedy_modularity_communities
    communities = greedy_modularity_communities(G)

    comm_map = {}
    for i, c in enumerate(communities):
        for node in c:
            comm_map[node] = i

    df_feat = pd.DataFrame({
        "User ID": list(G.nodes()),
        "degree": [degree[n] for n in G.nodes()],
        "clustering": [clustering[n] for n in G.nodes()],
        "deg_cent": [deg_cent[n] for n in G.nodes()],
        "betw": [betw[n] for n in G.nodes()],
        "eigen": [eigen[n] for n in G.nodes()],
        "community": [comm_map.get(n, -1) for n in G.nodes()]
    })

    return df_feat


#============================================================
#STEP 4: Build Feature Table (For Random Forest)
#=======================================================
def build_feature_table(df_users, df_graph):
    """
    Merges user attributes with graph features.
    """

    df = df_users.merge(df_graph, on="User ID")

    X = df[
        [
            'Follower Count',
            'Retweet Count',
            'Mention Count',
            'Verified',
            'degree',
            'clustering',
            'deg_cent',
            'betw',
            'eigen'
        ]
    ]

    y = df['Bot Label']
    return X, y


#============================================================
#STEP 5: Random Forest Model 
#=======================================================
def train_and_evaluate_rf(X, y):
    """
    Traditional ML baseline using Random Forest.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("Random Forest Results")
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    return clf


#=======================================================
#STEP 5: Graph Convolutional Network (GCN)
#=======================================================
class GCN(torch.nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.conv1 = GCNConv(num_features, 16)
        self.conv2 = GCNConv(16, 2)  # Binary classification

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


#Convert Graph + Features to PyTorch Geometric
def build_pyg_data(G, df):
    """
    Converts NetworkX graph and features into PyTorch Geometric format.
    """

    # Keep same node order
    node_mapping = {node: i for i, node in enumerate(G.nodes())}

    edge_index = torch.tensor(
        [[node_mapping[u], node_mapping[v]] for u, v in G.edges()],
        dtype=torch.long
    ).t().contiguous()

    # ---- IMPORTANT: match graph node order ----
    df = df.set_index("User ID").loc[list(G.nodes())].reset_index()

    X = torch.tensor(
        df[
            [
                'Follower Count',
                'Retweet Count',
                'Mention Count',
                'Verified'
            ]
        ].values,
        dtype=torch.float
    )

    y = torch.tensor(df['Bot Label'].values, dtype=torch.long)

    return Data(x=X, edge_index=edge_index, y=y)


#Train & Evaluate GCN
def train_and_evaluate_gcn(data, epochs=100):
    """
    Trains a Graph Convolutional Network.
    """

    model = GCN(data.num_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()

    model.eval()
    preds = out.argmax(dim=1)

    print("GCN Results")
    print(classification_report(data.y.numpy(), preds.numpy()))

    return model


#============================================================
#STEP 6: Export Graph for Gephi
#============================================================
def export_graph(G):
    nx.write_gexf(G, "twitter_similarity_graph.gexf")
    print("Graph exported to twitter_similarity_graph.gexf")


#============================================================
#MAIN PIPELINE
#============================================================
if __name__ == "__main__":

    df = load_twitter_data("bot_detection_data.csv")
    df = df.head(1500)

    G = build_similarity_graph(df)
    export_graph(G)

    df_graph = compute_graph_features(G)

    # ---------- Random Forest ----------
    X, y = build_feature_table(df, df_graph)
    rf_model = train_and_evaluate_rf(X, y)

    # ---------- GCN ----------
    pyg_data = build_pyg_data(G, df)
    gcn_model = train_and_evaluate_gcn(pyg_data)
