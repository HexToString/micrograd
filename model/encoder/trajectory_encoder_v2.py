import os
import json
import torch
import logging
import numpy as np
import torch.nn.functional as F

from typing import Optional, ClassVar, List
from scipy.fft import dct, idct
from sklearn.decomposition import PCA
from tokenizers import ByteLevelBPETokenizer
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast
from transformers.processing_utils import ProcessorMixin

logger = logging.getLogger(__name__)


class UniversalActionProcessor(ProcessorMixin):
    attributes: ClassVar[List[str]] = ["bpe_tokenizer"]
    bpe_tokenizer_class: str = "AutoTokenizer"

    def __init__(
        self,
        bpe_tokenizer: PreTrainedTokenizerFast,
        scale: float = 10,
        vocab_size: int = 1024,
        min_token: int = 0,
        *,
        action_dim: Optional[int] = None,
        time_horizon: Optional[int] = None,
        mean_val: Optional[List] = None,
        std_val: Optional[List] = None,
    ):
        self.scale = scale
        self.vocab_size = vocab_size
        self.min_token = min_token

        # Action horizon and dimension needed during decoding. These can be specified
        # in three ways (in order of priority):
        # 1. passed in as kwargs to decode()
        # 2. in the constructor
        # 3. cached from the last time decode() was called
        self.time_horizon = time_horizon
        self.action_dim = action_dim
        self.called_time_horizon = time_horizon
        self.called_action_dim = action_dim

        self.mean_val = mean_val
        self.std_val = std_val

        self.mean_val = mean_val
        self.std_val = std_val

        super().__init__(bpe_tokenizer)

    def __call__(self, action_chunk: np.array) -> np.array:
        assert action_chunk.ndim <= 3, "Only 3 dimensions supported: [batch, timesteps, action_dim]"
        if action_chunk.ndim == 2:
            action_chunk = action_chunk[None, ...]

        # action trunk normalization
        action_chunk_norm = (action_chunk - self.mean_val) / (self.std_val + 1e-8)

        # Cache the time horizon and action dimension for decoding
        self.called_time_horizon = action_chunk_norm.shape[-2]
        self.called_action_dim = action_chunk_norm.shape[-1]

        dct_coeff = dct(action_chunk_norm, axis=1, norm="ortho")
        dct_coeff = np.around(dct_coeff * self.scale)
        dct_coeff = dct_coeff[:, :5]
        tokens = []
        for elem in dct_coeff:
            token_str = "".join(map(chr, np.maximum(elem.flatten() - self.min_token, 0).astype(int)))
            tokens.append(self.bpe_tokenizer(token_str, max_length=40, truncation=True)["input_ids"])
        return tokens

    def decode(
        self,
        tokens: List[List[int]],
        *,
        time_horizon: Optional[int] = None,
        action_dim: Optional[int] = None,
    ) -> np.array:
        self.time_horizon = time_horizon or self.time_horizon or self.called_time_horizon
        self.action_dim = action_dim or self.action_dim or self.called_action_dim

        # Cache the time horizon and action dimension for the next call
        self.called_time_horizon = self.time_horizon
        self.called_action_dim = self.action_dim

        assert (
            self.time_horizon is not None and self.action_dim is not None
        ), "Tokenizer not initialized, call encode() once or pass in time_horizon and action_dim."

        decoded_actions = []
        for token in tokens:
            try:
                decoded_tokens = self.bpe_tokenizer.decode(token)
                decoded_dct_coeff = np.array(list(map(ord, decoded_tokens))) + self.min_token
                # decoded_dct_coeff = decoded_dct_coeff.reshape(-1, self.action_dim)

                target_len = self.time_horizon * self.action_dim
                cur_len = decoded_dct_coeff.size

                if cur_len < target_len:
                    # 不够 → 补 0
                    pad = target_len - cur_len
                    decoded_dct_coeff = np.concatenate([decoded_dct_coeff, np.zeros(pad, dtype=decoded_dct_coeff.dtype)])
                else:
                    # 太多 → 截断
                    decoded_dct_coeff = decoded_dct_coeff[:target_len]

                # reshape 成 [T, action_dim]
                decoded_dct_coeff = decoded_dct_coeff.reshape(self.time_horizon, self.action_dim)

                assert (
                    decoded_dct_coeff.shape
                    == (
                        self.time_horizon,
                        self.action_dim,
                    )
                ), f"Decoded DCT coefficients have shape {decoded_dct_coeff.shape}, expected ({self.time_horizon}, {self.action_dim})"
            except Exception as e:
                print(f"Error decoding tokens: {e}")
                print(f"Tokens: {token}")
                decoded_dct_coeff = np.zeros((self.time_horizon, self.action_dim))
            decoded_actions.append(idct(decoded_dct_coeff / self.scale, axis=0, norm="ortho"))

        decoded_actions = decoded_actions * self.std_val + self.mean_val  # 返归一化

        return np.stack(decoded_actions)

    @classmethod
    def fit(
        cls,
        action_data: List[np.array],
        scale: float = 10,
        vocab_size: int = 1024,
        *,
        time_horizon: Optional[int] = None,
        action_dim: Optional[int] = None,
        n_dct_coeff: int = None,
        mean_val: Optional[List] = None,
        std_val: Optional[List] = None,
    ) -> "UniversalActionProcessor":
        # Run DCT over all inputs and clip
        if n_dct_coeff is None:
            n_dct_coeff = time_horizon

        dct_tokens = [
            dct(a, axis=0, norm="ortho")[:n_dct_coeff].flatten()
            for a in action_data
        ]

        # Quantize and find min token
        max_token = int(np.around(np.concatenate(dct_tokens) * scale).max())
        min_token = int(np.around(np.concatenate(dct_tokens) * scale).min())
        min_vocab_size = max_token - min_token

        assert (
            min_vocab_size <= vocab_size
        ), f"Vocab size {vocab_size} is too small for the range of tokens {min_vocab_size}"
        if min_vocab_size + 100 > vocab_size:
            logging.warning(
                f"Initial alphabet size {min_vocab_size} is almost as large as the vocab"
                f"size {vocab_size}, consider increasing vocab size"
            )

        # Make token iterator for BPE training
        def _token_iter():
            for tokens in dct_tokens:
                rounded_tokens = np.around(tokens * scale) - min_token
                rounded_tokens = rounded_tokens.astype(int)
                string = "".join(map(chr, rounded_tokens))
                yield string

        # Train BPE tokenizer
        bpe = ByteLevelBPETokenizer()

        # Set up the entire range of possible tokens as the initial alphabet
        alphabet = [chr(i) for i in range(max_token - min_token + 1)]
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            show_progress=True,
            special_tokens=["<EOS>", "<PAD>"],
            initial_alphabet=alphabet,
            max_token_length=10000,
        )

        # Train the inner tokenizer (don't use ByteLevelBPETokenizer.train_from_iterator()
        # because it doesn't support custom alphabets)
        bpe._tokenizer.train_from_iterator(_token_iter(), trainer=trainer)

        return cls(
            PreTrainedTokenizerFast(tokenizer_object=bpe, clean_up_tokenization_spaces=False),
            scale=scale,
            vocab_size=vocab_size,
            min_token=min_token,
            time_horizon=time_horizon,
            action_dim=action_dim,
            mean_val=mean_val,
            std_val=std_val,
        )

class PCATokenizer:
    def __init__(self, config_path=None):
        """
        初始化 Tokenizer。
        如果提供了 config_path (json文件路径)，则自动加载模型。
        """
        self.params = {}
        self.is_fitted = False
        self.vocab_size = None
        
        if config_path:
            self.load_model(config_path)

    def fit(self, data, mean_val, std_val, save_json_path=None, n_components=20, n_bins=1024, scales=(1.0, 1.0, 1.0)):
        """
        训练 PCA 和量化参数。
        
        Args:
            data: [N, 25, 3] 的 dxdydyaw 数据 (numpy array)
            mean_val: [1, 1, 3] 均值
            std_val:  [1, 1, 3] 标准差
            save_json_path: 保存配置的 json 路径
            n_components: 保留的主成分数量
            n_bins: 量化桶数量
            scales: (dx_scale, dy_scale, dyaw_scale) 人工设定的缩放因子
        """
        print(f"开始训练 PCATokenizer... 数据形状: {data.shape}")
        
        # 1. 维度检查
        if data.shape[-1] != 3:
            raise ValueError(f"输入数据最后一维应该是 3 (dx, dy, dyaw)，实际是 {data.shape[-1]}")

        # 2. 标准化 (Z-Score)
        data_norm = (data - mean_val) / (std_val + 1e-8)
        
        # 3. 物理缩放 [1, 1, 3]
        scale_arr = np.array(scales).reshape(1, 1, 3)
        data_scaled = data_norm * scale_arr
        
        print("\n缩放后数据统计:")
        print(f"DX   列 - Min: {np.min(data_scaled[..., 0]):.4f}, Max: {np.max(data_scaled[..., 0]):.4f}")
        print(f"DY   列 - Min: {np.min(data_scaled[..., 1]):.4f}, Max: {np.max(data_scaled[..., 1]):.4f}")
        print(f"DYaw 列 - Min: {np.min(data_scaled[..., 2]):.4f}, Max: {np.max(data_scaled[..., 2]):.4f}")
        
        # 4. 展平 (Flatten) -> [N, 25*3=75]
        N, T, C = data.shape
        data_flat = data_scaled.reshape(N, -1)
        
        # 5. PCA 拟合
        pca = PCA(n_components=n_components)
        pca.fit(data_flat)
        
        # 获取 PCA 系数 [N, n_components] 用以计算量化边界
        latent_codes = pca.transform(data_flat)
        
        # 6. 计算量化边界 (Percentile Clipping)
        q_min = np.quantile(latent_codes, 0.001, axis=0) # 0.1%
        q_max = np.quantile(latent_codes, 0.999, axis=0) # 99.9%
        q_max = np.maximum(q_max, q_min + 1e-6) # 防止除零
        
        # 7. 保存参数到内存
        self.params = {
            # 基础统计量
            'data_mean': mean_val,          
            'data_std': std_val,
            'scales': scale_arr,
            'original_shape': [T, C], # [25, 3]
            
            # PCA 核心参数
            'pca_components': pca.components_, # [n_components, 75] -> npy
            'pca_mean': pca.mean_,             # [75] -> json
            
            # 量化参数
            'q_min': q_min,
            'q_max': q_max,
            'n_bins': n_bins,
            'n_components': n_components
        }
        
        self.is_fitted = True
        self.vocab_size = n_bins
        print(f"训练完成。保留主成分: {n_components}, 解释方差比: {np.sum(pca.explained_variance_ratio_):.4f}")
        
        if save_json_path:
            self.save_model(save_json_path)

    def __call__(self, trajectory, num_components=None):
        """Encode: [..., 25, 3] -> [..., n_components] (Token IDs)"""
        if not self.is_fitted: raise RuntimeError("Tokenizer 未训练")
        
        x = np.array(trajectory)
        input_shape = x.shape
        # if input_shape[-2:] != (25, 3) or input_shape[-2:] != (14, 3):
            # raise ValueError(f"输入维度错误，期望 [..., 25, 3]，实际 {input_shape}")
        
        target_k = num_components if num_components is not None else self.params['n_components']
            
        # 1. 预处理
        x_norm = (x - self.params['data_mean']) / (self.params['data_std'] + 1e-8)
        x_scaled = x_norm * self.params['scales']
        x_flat = x_scaled.reshape(*input_shape[:-2], -1)
        
        # 2. PCA 投影 (纯 Numpy 实现)
        # (X - mu) @ V.T
        x_centered = x_flat - self.params['pca_mean']
        latent = np.dot(x_centered, self.params['pca_components'][:target_k].T)
        
        # 3. 量化
        return self._quantize(latent, num_components=target_k)

    def decode(self, token_ids, num_components=None):
        """Decode: [..., n_components] (Token IDs) -> [..., 25, 3]"""
        if not self.is_fitted: raise RuntimeError("Tokenizer 未训练")
        
        token_ids = np.array(token_ids)
        target_k = num_components if num_components is not None else token_ids.shape[-1]
        
        # 截断输入以匹配 target_k
        token_ids = token_ids[..., :target_k]
        
        # 1. 反量化
        latent = self._dequantize(token_ids, num_components=target_k)
        
        # 2. PCA 重构
        # Z @ V + mu
        x_recon_flat = np.dot(latent, self.params['pca_components'][:target_k]) + self.params['pca_mean']
        
        # 3. 后处理
        current_batch_dims = list(token_ids.shape[:-1])
        ori_shape_dims = list(self.params['original_shape']) # [25, 3]
        target_shape = current_batch_dims + ori_shape_dims
        
        x_recon_scaled = x_recon_flat.reshape(target_shape)
        
        x_recon_norm = x_recon_scaled / self.params['scales']
        x_recon = x_recon_norm * (self.params['data_std'] + 1e-8) + self.params['data_mean']
        
        return x_recon

    def _quantize(self, latent_codes, num_components):
        q_min = self.q_min
        q_max = self.q_max
        n_bins = self.params['n_bins']
        
        codes_clipped = np.clip(latent_codes, q_min, q_max)
        codes_norm = (codes_clipped - q_min) / (q_max - q_min)
        ids = np.round(codes_norm * (n_bins - 1)).astype(np.int32)
        return np.clip(ids, 0, n_bins - 1)

    def _dequantize(self, ids, num_components):
        q_min = self.q_min
        q_max = self.q_max
        n_bins = self.params['n_bins']
        
        ids = ids.astype(np.float32)
        codes_norm = ids / (n_bins - 1)
        return codes_norm * (q_max - q_min) + q_min

    def save_model(self, json_path):
        """
        保存模型：
        1. pca_components 保存为同名 _basis.npy
        2. 其他参数保存为 .json
        """
        if not self.is_fitted: raise RuntimeError("模型未训练，无法保存")
        
        # 1. 准备路径
        base_name = os.path.splitext(json_path)[0]
        npy_path = base_name + "_basis.npy"
        
        # 2. 保存大矩阵到 npy
        np.save(npy_path, self.params['pca_components'])
        print(f"PCA基矩阵已保存至: {npy_path}")
        
        # 3. 准备 JSON 数据 (numpy -> list)
        json_dict = {}
        for k, v in self.params.items():
            if k == 'pca_components':
                continue # 已经在 npy 里了
            
            if isinstance(v, np.ndarray):
                json_dict[k] = v.tolist()
            else:
                json_dict[k] = v
        
        json_dict['basis_file'] = os.path.basename(npy_path)
        
        with open(json_path, 'w') as f:
            json.dump(json_dict, f, indent=4)
        print(f"Token配置已保存至: {json_path}")

    def load_model(self, json_path):
        """
        加载模型
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到配置文件: {json_path}")
            
        # 1. 加载 JSON
        with open(json_path, 'r') as f:
            json_dict = json.load(f)
        
        self.params = {}
        basis_filename = json_dict.pop('basis_file', None)
        
        # 2. 还原参数
        for k, v in json_dict.items():
            if k == 'original_shape':
                self.params[k] = list(v)
            elif isinstance(v, list):
                self.params[k] = np.array(v)
            else:
                self.params[k] = v
        
        # 3. 加载 NPY 基矩阵
        if basis_filename:
            npy_path = os.path.join(os.path.dirname(json_path), basis_filename)
            if not os.path.exists(npy_path):
                raise FileNotFoundError(f"配置文件引用了 {basis_filename}，但在 {npy_path} 未找到")
            
            self.params['pca_components'] = np.load(npy_path)
        else:
            raise ValueError("JSON 文件中缺少 'basis_file' 字段，无法加载 PCA 基")
            
        self.is_fitted = True
        self.vocab_size = self.params['n_bins']
        self.time_horizon = self.params['original_shape'][0]
        self.action_dim = self.params['original_shape'][1]
        self.q_min = min(self.params['q_min'])
        self.q_max = max(self.params['q_max'])
        
        print(f"Tokenizer 加载成功 | Config: {json_path} | Basis: {basis_filename}")


class TrajTokenizer(torch.nn.Module):
    def __init__(
        self,
        token_file="/data-algorithm-hl/lillian.xia/work/plannn2/tokenizer/my_fast_tokenizer_5s_1596_scale20_noq_addspecialtoken",
        vocab_size=2085,
        hidden_size=1024,
        traj_size=2048,
        begin_size=1,
        learnable_size=35,
        end_size=1,
        meta_action_size=2,
        sequence_size=36,
        use_default_prob=1.0,
        encode_type="dct",
        cat_hist_dxdydaw=False,
        hist_dxdydaw_num=4,
        mtp_last_num=None,
        mode="train",
    ) -> None:
        """
        embeds: waypoint embedding
        labels: next waypoint token ids
        masks: traj_masks
        """
        super().__init__()
        self.mode = mode
        self.sequence_size = 1 + learnable_size + meta_action_size
        self.use_default_prob = use_default_prob
        # self.mtp_last_num = mtp_last_num
        # if self.mtp_last_num is None:
        #     self.mtp_last_num = sequence_size

        self.has_begin_token = True
        self.traj_size = traj_size
        self.learnable_size = learnable_size
        self.pad_token_id = vocab_size - 1
        # self.begin_index = traj_size
        self.begin_main_token_id = self.traj_size
        self.begin_meta_action_token_id = self.traj_size + 1
        self.meta_action_size = meta_action_size
        self.vocab_size = vocab_size

        # if traj_size + begin_size + learnable_size + end_size != vocab_size:
        #     raise ValueError(f"{traj_size + begin_size + learnable_size + end_size} != {vocab_size} !")

        self.cat_hist_dxdydaw = cat_hist_dxdydaw
        self.hist_dxdydaw_num = hist_dxdydaw_num
        self.encode_type = encode_type
        if encode_type == "dct":
            self.vehicle_tokenizer = UniversalActionProcessor.from_pretrained(token_file, trust_remote_code=True)
            self.vehicle_tokenizer.mean_val = np.array(self.vehicle_tokenizer.mean_val)
            self.vehicle_tokenizer.std_val = np.array(self.vehicle_tokenizer.std_val)
        elif encode_type == "pca":
            self.vehicle_tokenizer = PCATokenizer(token_file)

        if hidden_size is not None:
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size, padding_idx=self.pad_token_id)

        self.main_action_length = 15
        self.set_default = None # control default outside
            
    def forward(self, input_dict):
        batch_size = input_dict["batch_size"]
        traj_next_waypoint = input_dict.get("traj_next_waypoint", None)
        traj_masks = input_dict.get("egos_pred_mask", None)
        default_ids = torch.arange(
            self.traj_size,
            self.traj_size + self.sequence_size,
            device=self.embed_tokens.weight.device
        ).repeat(batch_size, 1)

        extra_output = {}
        if traj_next_waypoint is not None:
            if self.cat_hist_dxdydaw:
                his_traj_next_waypoint = input_dict.get("his_traj_next_waypoint", None) # B, N, 3
                assert his_traj_next_waypoint.shape[1] == self.hist_dxdydaw_num, f"hist_dxdydaw_num: {his_traj_next_waypoint.shape[1]} != {self.hist_dxdydaw_num}"
                traj_next_waypoint = torch.cat([his_traj_next_waypoint, traj_next_waypoint], dim=1)
            assert traj_next_waypoint.shape[1] == self.vehicle_tokenizer.time_horizon, f"{traj_next_waypoint.shape[1]} != {self.vehicle_tokenizer.time_horizon}"

            _, next_wp_ids = self.encode(traj_next_waypoint) # B, N, 3 -> B, 40
            
            # labels = torch.cat([torch.ones_like(next_wp_ids[:, :1]) * self.traj_size, next_wp_ids], dim=1)
            
            labels = []
            masks = []
            meta_action_labels = input_dict["meta_action_label"] # B, 2
            
            for sample_index, (_main_label, _meta_action) in enumerate(zip(next_wp_ids, meta_action_labels)):
                # token ids: <begin_meta_action_token>, <meta_action_i>..., <begin_main_token>, <main_0>, <main_1>, ..., <main_n>
                label = torch.cat(
                    [
                        _main_label.new_tensor([self.begin_meta_action_token_id]),
                        _meta_action.long(),
                        _main_label,
                    ],
                    dim=0,
                )
                mask = label.new_ones(label.size(0), dtype=torch.float32)
                
                assert len(label) == self.sequence_size, f"label length {len(label)} != sequence_size {self.sequence_size} !"
                
                labels.append(label)
                masks.append(mask)
            
            labels = torch.stack(labels, dim=0) # B, max_len
            masks = torch.stack(masks, dim=0) # B, max_len
            
            # 训练时，labels 包含 <begin_token> 和 main action token；推理时，labels 只包含 main action token
            masks = masks[:, 1:].contiguous() # B, N -> B, N-1
            
            rec_egos_gt_traj = self.decode(encode_tokens=next_wp_ids)[0][..., :2]
            extra_output = {"rec_egos_gt_traj": rec_egos_gt_traj}

            traj_ids = torch.clone(labels)
            # if self.training:
            #     default_random_mask = (
            #         torch.rand(batch_size, device=traj_next_waypoint.device)
            #         < self.use_default_prob
            #     )
            #     if self.set_default is not None:
            #         default_random_mask[0] = self.set_default
            #         self.set_default = None
            #     num = traj_ids.shape[1]
            #     traj_ids[default_random_mask, -self.mtp_last_num:] = default_ids[default_random_mask, -self.mtp_last_num:]

            embeds = self.embed_tokens(traj_ids) # B, N+1, C        
            pe = torch.zeros_like(embeds) # B, N+1, C
        else:
            labels = None
            traj_ids = default_ids
            embeds = self.embed_tokens(traj_ids) # B, N+1, C
            masks = torch.ones_like(embeds[:, :-1, 0])
            pe = torch.zeros_like(embeds) # B, N+1, C

        extra_output["pe"] = pe

        # masks = torch.ones_like(embeds[:, :-1, 0])
        masks = masks * (traj_masks.sum(-1, keepdim=True) > 0)

        if embeds.shape[1] > self.sequence_size:
            raise RuntimeError(f"embeds sequence size is bigger than {self.sequence_size} !")
        return embeds, labels, masks, extra_output
    
    def ids_to_embed(self, encode_tokens, is_begin_index=False, input_dict=None, keeplast=True):
        # encode_tokens: B, K
        extra_output = {}
        embed = self.embed_tokens(encode_tokens) # B, K, C
        if keeplast:
            embed = embed[:, -1:]
        return embed, extra_output

    def encode(self, next_wp_trajectory):
        device = next_wp_trajectory.device
        if self.encode_type == "dct":
            batch_ids = self.vehicle_tokenizer(next_wp_trajectory.cpu().numpy())
            for i in range(len(batch_ids)):
                if len(batch_ids[i]) < self.sequence_size-1:
                    batch_ids[i].append(0)
                    batch_ids[i].extend([1] * (self.sequence_size-1 - len(batch_ids[i])))
        elif self.encode_type == "pca":
            batch_ids = self.vehicle_tokenizer(
                next_wp_trajectory.cpu().numpy(), 
                num_components=self.main_action_length,
            )
        batch_ids = torch.tensor(batch_ids, device=device).long()
        return next_wp_trajectory, batch_ids

    def decode(self, encode_tokens=None, encode_next_wps=None):
        if encode_tokens is not None:
            device = encode_tokens.device
            if self.encode_type == "dct":
                pred_label = encode_tokens
                end = torch.where((pred_label==0).float().cumsum(1)==1, torch.arange(pred_label.size(1), device=pred_label.device), float('inf')).min(1).values
                end = torch.where(end.isinf(), pred_label.size(1), end).long()
                label_token = [pred_label[i, :end[i]] for i in range(pred_label.size(0))]
                next_wp_trajectory = self.vehicle_tokenizer.decode(label_token)
            elif self.encode_type == "pca":
                next_wp_trajectory = self.vehicle_tokenizer.decode(
                    encode_tokens.cpu().numpy(), 
                    num_components=self.main_action_length,
                )
            next_wp_trajectory = torch.from_numpy(next_wp_trajectory).float().to(device)
            if self.cat_hist_dxdydaw:
                next_wp_trajectory = next_wp_trajectory[:, self.hist_dxdydaw_num:]
        elif encode_next_wps is not None:
            next_wp_trajectory = encode_next_wps


        input_dtype = next_wp_trajectory.dtype
        next_wp_trajectory = next_wp_trajectory.float()

        # next_wp_trajectory: B, N, 3
        yaw = torch.cumsum(next_wp_trajectory[:, :, 2], dim=1) # B, N 
        delta_yaw = torch.arctan2(next_wp_trajectory[:, :, 1], next_wp_trajectory[:, :, 0]) # B, N
        line_yaw = torch.cat([delta_yaw[:, 0:1], delta_yaw[:, 1:] + yaw[:, :-1]], dim=-1) # B, N
        line_length = torch.sqrt((next_wp_trajectory[:, :, :2]**2).sum(-1)) # B, N
        x_delta = line_length * torch.cos(line_yaw) # B, N
        y_delta = line_length * torch.sin(line_yaw) # B, N
        x = torch.cumsum(x_delta, dim=1)
        y = torch.cumsum(y_delta, dim=1)
        trajectory = torch.stack([x, y, yaw], dim=-1) # B, N, 3

        trajectory = trajectory.to(input_dtype)
        next_wp_trajectory = next_wp_trajectory.to(input_dtype)
        return trajectory, next_wp_trajectory
