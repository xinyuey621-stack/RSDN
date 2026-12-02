"""The original 712 dispatcher restricted to the released RSDN model."""
from models.DNE_KL_RL_speed_coo_pretrain712 import FreeKD_DNE_QL_speed


class NodeEmbedding_speed:
    def __init__(self, args=None, graph=None, node_label=None,
                 neighbors_dict=None, name='Train Graph'):
        self.args = args
        self.graph = graph
        self.neighbors_dict_all = neighbors_dict

    def get_embeddings(self, method, feat=None, node_label=None,
                       feat_text=None, embed_size=256):
        if method != 'FreeKD_DNE_QL_speed':
            raise ValueError('Only the RSDN/712 core is included.')
        model = FreeKD_DNE_QL_speed(
            self.graph, feat=feat, neighbors_dict_all=self.neighbors_dict_all,
            args=self.args, hidden_dim=embed_size, num_pos_features=256,
            gamma=0.5, lr=1e-3, mu=0.5, rho=0.5)
        model.train_step(batch_size=self.args.batch_size, epochs=self.args.epochs,
                         walk_number=self.args.walk_number, walk_length=self.args.walk_length,
                         p=self.args.p, q=self.args.q)
        return model.get_embeddings()  # (FUSE, phi, psi)

