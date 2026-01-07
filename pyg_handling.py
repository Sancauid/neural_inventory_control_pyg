from torch_geometric.data import Data
from torch.utils.data import Dataset
import torch
from torch_geometric.nn import MessagePassing

class InventoryGNNLayer(MessagePassing):
    def __init__(self, node_mlp, edge_mlp):
        # aggr='add' replaces aggregate_messages()
        super().__init__(aggr='add', flow='source_to_target')
        self.node_mlp = node_mlp
        self.edge_mlp = edge_mlp

    def forward(self, x, edge_index, edge_attr):
        # 1. Update Edges (Logic from message_passing_step)
        src, dst = edge_index
        edge_input = torch.cat([x[src], x[dst], edge_attr], dim=-1)
        edge_update = self.edge_mlp(edge_input)
        new_edge_attr = edge_attr + edge_update # Residual
        
        # 2. Update Nodes (Logic from aggregate_messages + node_update)
        # propagate calls message() -> aggregate() -> update()
        new_x = self.propagate(edge_index, x=x, edge_attr=new_edge_attr)
        
        return new_x, new_edge_attr

    def message(self, edge_attr):
        # What flows along the edge? The updated edge features.
        return edge_attr

    def update(self, aggr_out, x):
        # aggr_out = Sum of incoming edge features
        # x = Current node features
        node_input = torch.cat([x, aggr_out], dim=-1)
        node_update = self.node_mlp(node_input)
        return x + node_update # Residual


class GraphWrapper(Dataset):
    def __init__(self, legacy_dataset, topology_config):
        self.legacy_dataset = legacy_dataset
        self.topology_config = topology_config

    def __len__(self):
        return len(self.legacy_dataset)

    def __getitem__(self, idx):
        legacy_sample = self.legacy_dataset[idx]
        x = self.get_x(legacy_sample)
        edge_index = self.get_edge_index(legacy_sample)
        edge_attr = self.get_edge_attr(legacy_sample)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.demands = legacy_sample['demands'] 
        return data

    def get_x(self, legacy_sample):
        num_stores = len(legacy_sample['initial_inventories'])
        num_warehouses = len(legacy_sample['initial_warehouse_inventories'])
        num_suppliers = 1
        total_nodes = num_suppliers + num_warehouses + num_stores

        IDX_INV = 0
        IDX_HOLD = 1
        IDX_UNDER = 2
        IDX_MEAN = 3
        IDX_STD = 4
        IDX_IS_STORE = 5
        IDX_IS_WH = 6
        
        wh_state_dim = legacy_sample['initial_warehouse_inventories'].shape[1] 
        st_state_dim = legacy_sample['initial_inventories'].shape[1]
        max_inv_dim = max(wh_state_dim, st_state_dim)

        # Total columns = (Inventory Slots) + (Static Features)
        NUM_FEATURES = max_inv_dim + 6 

        x = torch.zeros(total_nodes, NUM_FEATURES)

        # Now we fill the warehouse nodes
        # IMPORTANT: Edge case is when there is only one warehouse, we must make the code work for that as well
        wh_start = num_suppliers
        wh_end = wh_start + num_warehouses
        wh_rows = x[wh_start:wh_end] 

        wh_rows[:, 0:wh_state_dim] = legacy_sample['initial_warehouse_inventories']
        wh_rows[:, max_inv_dim] = legacy_sample['warehouse_holding_costs']
        wh_rows[:, max_inv_dim + 5] = 1.0
    
        # Now we fill the stores nodes

        st_start = wh_end
        st_end = st_start + num_stores
        st_rows = x[st_start:st_end]

        st_rows[:, 0:st_state_dim] = legacy_sample['initial_inventories']
        st_rows[:, max_inv_dim] = legacy_sample['holding_costs']
        st_rows[:, max_inv_dim + 1] = legacy_sample['underage_costs']
        st_rows[:, max_inv_dim + 2] = legacy_sample['mean']
        st_rows[:, max_inv_dim + 3] = legacy_sample['std']
        st_rows[:, max_inv_dim + 4] = 1.0

        return x

    def get_edge_index(self, legacy_sample):
        
        num_warehouses = len(legacy_sample['initial_warehouse_inventories'])
        wh_start = 1
        st_start = wh_start + num_warehouses
        
        sources = []
        targets = []

        # 1. SUPPLIER -> WAREHOUSES
        # Node 0 connects to Node 1, Node 2...
        for w in range(num_warehouses):
            sources.append(0)           # Supplier
            targets.append(wh_start + w) # Global Warehouse ID

        # 2. WAREHOUSE -> STORES (Parsing Config)
        # topology_config is the matrix [[0,0,1..], [1,1,1..]]
        
        for w_local_idx, connections in enumerate(self.topology_config):
            global_wh_id = wh_start + w_local_idx
            
            for s_local_idx, is_connected in enumerate(connections):
                if is_connected == 1:
                    global_st_id = st_start + s_local_idx
                    
                    sources.append(global_wh_id)
                    targets.append(global_st_id)

        # WE NEED TO HANDLE TRANSHIPMENT CASE
        # 3. WAREHOUSE SELF-LOOPS (For Inventory Holding)
        for w in range(num_warehouses):
            global_wh_id = wh_start + w
            sources.append(global_wh_id)
            targets.append(global_wh_id)

        # Convert to tensor [2, Num_Edges]
        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        
        return edge_index

    def get_edge_attr(self, legacy_sample):
        edge_attrs = []
        
        # 1. Supplier -> Warehouses
        wh_leads = legacy_sample['warehouse_lead_times']
        for w in range(len(wh_leads)):
            edge_attrs.append(wh_leads[w])

        # 2. Warehouse -> Stores
        store_leads = legacy_sample['lead_times'] 
        
        for w_local_idx, connections in enumerate(self.topology_config):
            for s_local_idx, is_connected in enumerate(connections):
                if is_connected == 1:
                    lt = store_leads[s_local_idx, w_local_idx]
                    edge_attrs.append(lt)

        # 3. Self-Loops
        num_warehouses = len(wh_leads)
        for _ in range(num_warehouses):
            edge_attrs.append(0.0)

        # Convert to tensor [19, 1]
        return torch.tensor(edge_attrs).unsqueeze(1)