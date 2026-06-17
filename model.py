import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, GATConv

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=2):
        super(GAT, self).__init__()
        self.gat1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            dropout=0.2
        )
        self.gat2 = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=out_channels,
            heads=1,
            dropout=0.2
        )
        self.Mish = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = self.Mish(x)
        x = self.gat2(x, edge_index)
        return x
       

class Co_Brain(torch.nn.Module):
    def __init__(self, args, in_feats, hidden_size,out_size):
        super(Co_Brain,self).__init__()
        self.args = args
        self.in_feats =in_feats
        self.hidden_size = hidden_size
        self.out_size = out_size
        self.multi_numROI = args.multi_numROI
        self.keep_nodes = args.multi_keep

        self.fcl = nn.Linear(self.multi_numROI[0]+3, in_feats)
        self.fcr = nn.Linear(self.multi_numROI[1]+3, in_feats)
        self.fcl1 = nn.Linear(self.multi_numROI[0], in_feats)
        self.fcr1 = nn.Linear(self.multi_numROI[1], in_feats)

        self.conv = GCNConv(in_feats, hidden_size)
        self.conv1 = GCNConv(hidden_size, hidden_size)
        self.mlp = nn.Linear(hidden_size,out_size)

        self.GAT1 = GAT(in_feats,hidden_size,hidden_size)
        self.GAT2 =  GAT(in_feats,hidden_size,hidden_size)

        self.fcattention = nn.Linear(in_feats,out_size)      
        self.conv4 = GCNConv(hidden_size, hidden_size)
        self.Mish = nn.ReLU()
        
        self.fc1 = nn.Sequential(
            nn.Linear(out_size*2, in_feats),
            nn.ReLU(),
            nn.Linear(in_feats, 2),
            # nn.BatchNorm1d(out_size)
        )

        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(p=args.dropout_ratio)

    def forward(self,g1,g2):
        x1, edge_index1, batch1,num_graphs1 = g1.x, g1.edge_index,g1.batch,g1.num_graphs
        x2, edge_index2, batch2,num_graphs2 = g2.x, g2.edge_index,g2.batch,g2.num_graphs

        x1 = self.fcl(x1);x2 = self.fcr(x2)
        out1 = self.GAT1(x1,edge_index1)
        out2 = self.GAT2(x2,edge_index2)
        
        h1,sub_batch1 = self.RW_subgraph(out1,g1,self.keep_nodes[0],self.args.sub_graph)
        h2,sub_batch2 = self.RW_subgraph(out2,g2,self.keep_nodes[1],self.args.sub_graph)
        h1 = self.mlp(h1)
        h2 = self.mlp(h2)

        h1 = global_mean_pool(h1, sub_batch1)
        h2 = global_mean_pool(h2, sub_batch2)


        c_loss = contrastive_infoloss(h1,h2)

        x = torch.cat([h1,h2], dim=1)
        out = self.fc1(x)

        return c_loss,out
    def RW_subgraph(self,h,data,start_list,walk_length):
        edge_index = data.edge_index
        batch = data.batch
        all_visited_nodes = set()
        start_nodes = []
        start_nodes = torch.tensor(start_list, dtype=torch.long)

        for start_node in start_nodes:
            walk = [start_node]
            choice_node = {start_node}
            current_node = start_node
            for _ in range(walk_length - 1):
                neighbors = torch.cat([edge_index[1][edge_index[0] == current_node]]).tolist()
                neighbors = [node for node in neighbors if node not in choice_node]
                if not neighbors:
                    break
                current_node = random.choice(neighbors)
                walk.append(current_node)
                choice_node.add(current_node)
            all_visited_nodes.update(choice_node)
        all_visited_nodes = torch.tensor(list(all_visited_nodes))
        visited_nodes = []
        for i in range(data.num_graphs):
            visited_nodes.extend([node + i * h.size(0) // data.num_graphs for node in all_visited_nodes])
        visited_nodes = torch.tensor(visited_nodes)

        subgraph_x = h[visited_nodes]
        subgraph_batch = batch[visited_nodes]
        return subgraph_x,subgraph_batch

def contrastive_loss(h, z, temperature=0.6):
    batch_size = h.size(0)
    h = F.normalize(h, dim=1)
    z = F.normalize(z, dim=1)

    similarity_matrix = torch.mm(h, z.t())  # (batch_size, batch_size)
    similarity_matrix /= temperature
    
    positive_samples = torch.diag(similarity_matrix)
    logsumexp = torch.logsumexp(similarity_matrix, dim=1)

    loss = -positive_samples + logsumexp
    loss = loss.mean()
    
    return loss

def contrastive_infoloss(x1, x2, temperature=0.6):
    x1 = F.normalize(x1, p=2, dim=1)
    x2 = F.normalize(x2, p=2, dim=1)
    logits = torch.matmul(x1, x2.t()) / temperature
    labels = torch.eye(x1.shape[0], dtype=torch.float, device=x1.device)
    loss = F.cross_entropy(logits, labels)
    return loss
