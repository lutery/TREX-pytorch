import torch
import torch.utils.data as data_utils
import pickle
import numpy as np
import os
import pdb

def rank_collate_func(items):  # items：长度 = batch_size 的列表，每个元素是 __getitem__ 的四元组
    item_list = [[], [], [], []]
    for item in items:
        item_list[0].append(item[0].float()) # 轨迹（观察，动作或者两个连续的观察片段）
        item_list[2].append(item[2].float()) # 轨迹 （观察，动作或者两个连续的观察片段）
        item_list[1].append(item[1]) # 对应每一个片段的奖励之和
        item_list[3].append(item[3])
    item_list[1] = torch.Tensor(item_list[1]).float()
    item_list[3] = torch.Tensor(item_list[3]).float()
    return item_list

class RankingLimitDataset(data_utils.Dataset):
    def __init__(self, traj_files, pair_nums, state_dim, action_dim, mode='state_only', traj_len=50, seed=1234):
        '''
        traj_len: 这个应该是投入训练是，将轨迹切片为traj_len小长度
        pair_nums: 每个训练演示文件的轨迹数量
        '''
        self.pairs1 = [] # 存储冲
        self.pairs2 = []
        '''
        self.trajs                      list，长度 = 文件数 × 500（两个文件 → 1000）
        │
        ├─ self.trajs[0]                list，一条轨迹，长度 = T+1（实测 8 ~ 1001，中位数 55）
        │   │
        │   ├─ self.trajs[0][0]         np.ndarray，形状 (14,)，dtype float64 —— 第 0 步
        │   │     ├─ [0:11]  obs     = [1.246, 0.005, -0.0, 0.001, -0.003, -0.005, -0.003, -0.003, 0.004, -0.001, 0.0]
        │   │     │             ├─ [0:5]  qpos[1:]  → 身高 z、躯干角、thigh/leg/foot 三个关节角
        │   │     │             └─ [5:11] clip(qvel, -10, 10) → 6 个速度
        │   │     └─ [11:14] action = [-0.41, -1.918, -1.502]   ← thigh/leg/foot 三个力矩
        │   │
        │   ├─ self.trajs[0][1]         第 1 步，同样是 (14,)
        │   ├─ ...
        │   └─ self.trajs[0][T]         最后一步：obs 真实，action 是 dummy 的 [0, 0, 0]
        │
        ├─ self.trajs[1]                另一条轨迹
        ├─ ...
        └─ self.trajs[999]
        '''
        self.trajs = [] # 存储这所有示范数据的轨迹信息（包含obs 和 action）
        self.jump_steps = 1

        np.random.seed(seed)

        self.traj_index = 0 # 这个
        for i in range(len(traj_files)):
            loaded_data = pickle.load(open(traj_files[i], 'rb'))
            self.trajs += loaded_data['traj']
            all_pairs = self.get_all_pairs(loaded_data['traj'], loaded_data['reward'], traj_len)
            if pair_nums is not None:
                # 从 all_pairs 按照原始轨迹数量随机抽样 索引，后于后续样本提取数据
                sample_idx1 = np.random.choice(len(all_pairs), pair_nums[i], replace=False)
                self.pairs1 += [all_pairs[idx] for idx in sample_idx1]
                sample_idx2 = np.random.choice(len(all_pairs), pair_nums[i], replace=False)
                self.pairs2 += [all_pairs[idx] for idx in sample_idx2]
            else:
                self.pairs1 += all_pairs
                self.pairs2 += all_pairs
        self.traj_len = traj_len
        self.mode = mode
        self.state_dim = state_dim
        self.action_dim = action_dim
        ## different for different envs
        self.action_limit = [-1., 1.]
        np.random.seed(seed)
        self.pairs1 = np.random.permutation(self.pairs1) # 这个应该就是用于训练的实际样本，如果有传入多个轨迹，则会从不同轨迹进行抽样
        self.pairs2 = np.random.permutation(self.pairs2)
        

    def get_all_pairs(self, trajs, rewards, traj_len):
        all_pairs = [] # 返回时一个list，每一个list中时一个数组，每一个数组存储这=是第几条轨迹，第几个切片的轨迹奖励之和是多少[轨迹编号, 第几个片段, 片段奖励之和]
        # 这里是按照 traj_len 长度，将新轨迹 切分为多个长度，增加样本的数量
        for i in range(len(trajs)):
            if traj_len > 0:
                for j in range(max(1, len(rewards[i])-traj_len*self.jump_steps+1)):
                    all_pairs.append([self.traj_index,j,np.sum(rewards[i][j:j+traj_len*self.jump_steps:self.jump_steps])])
            else:
                all_pairs.append([self.traj_index,0,np.sum(rewards[i][::self.jump_steps])])
            self.traj_index += 1
        return all_pairs

    def __getitem__(self, index):
        traj1 = self.trajs[int(self.pairs1[index][0])] #  # 第 1 列：轨迹编号 → 取出整条轨迹，这里采用 int是因为在 np.random.permutation 中 返回后的类型是float
        traj2 = self.trajs[int(self.pairs2[index][0])] # 第二条来自另一张表（随机配对）
        rew1 = self.pairs1[index][2] # 提取轨迹对应的奖励和
        rew2 = self.pairs2[index][2] 
        ret_traj1 = []
        ret_traj2 = []
        # 将对应轨迹内所有的片段去除并返回
        for i in range(0, min(self.traj_len*self.jump_steps, len(traj1)), self.jump_steps):
            if self.mode == 'state_only': # 只从轨迹中提取obs
                ret_traj1.append(traj1[int(self.pairs1[index][1])+i][0:self.state_dim])
            elif self.mode == 'state_pair': # 组合当前obs和下一个obs
                ret_traj1.append(np.concatenate([traj1[int(self.pairs1[index][1])+i][0:self.state_dim], traj1[int(self.pairs1[index][1])+i+1][0:self.state_dim]], axis=0))
            elif self.mode == 'state_action': # 完整提取轨迹中的obs和对应的actin ，并将action的值限制在-1～1之间
                r_pairs = np.array(traj1[int(self.pairs1[index][1])+i])
                r_pairs[self.state_dim:] = np.clip(r_pairs[self.state_dim:], self.action_limit[0], self.action_limit[1])
                ret_traj1.append(r_pairs)
            else:
                raise NotImplementedError
        ret_traj1 = np.array(ret_traj1)

        for i in range(0, min(self.traj_len*self.jump_steps, len(traj2)), self.jump_steps):
            if self.mode == 'state_only':
                ret_traj2.append(traj2[int(self.pairs2[index][1])+i][0:self.state_dim])
            elif self.mode == 'state_pair':
                ret_traj2.append(np.concatenate([traj2[int(self.pairs2[index][1])+i][0:self.state_dim], traj2[int(self.pairs2[index][1])+i+1][0:self.state_dim]], axis=0))
            elif self.mode == 'state_action':
                r_pairs = np.array(traj2[int(self.pairs2[index][1])+i])
                r_pairs[self.state_dim:] = np.clip(r_pairs[self.state_dim:], self.action_limit[0], self.action_limit[1])
                ret_traj2.append(r_pairs)
            else:
                raise NotImplementedError
        ret_traj2 = np.array(ret_traj2)

        #  (片段1, 奖励和1, 片段2, 奖励和2)
        return torch.from_numpy(ret_traj1), rew1, torch.from_numpy(ret_traj2), rew2

    def __len__(self):
        return len(self.pairs1)

class RankingLimitTrajDataset(RankingLimitDataset):
    def __init__(self, traj_files, pair_nums, state_dim, action_dim, mode='state_only', seed=1234):
        super(RankingLimitTrajDataset, self).__init__(traj_files, pair_nums, state_dim, action_dim, mode, -1, seed)

    def __getitem__(self, index):
        traj1 = self.trajs[int(self.pairs1[index][0])]
        traj2 = self.trajs[int(self.pairs2[index][0])]
        rew1 = self.pairs1[index][2]
        rew2 = self.pairs2[index][2]
        ret_traj1 = []
        ret_traj2 = []
        for i in range(0, len(traj1)-1, self.jump_steps):
            if self.mode == 'state_only':
                ret_traj1.append(traj1[i][0:self.state_dim])
            elif self.mode == 'state_pair':
                ret_traj1.append(np.concatenate([traj1[i][0:self.state_dim], traj1[i+1][0:self.state_dim]], axis=0))
            elif self.mode == 'state_action':
                ret_traj1.append(traj1[i])
            else:
                raise NotImplementedError
        ret_traj1 = np.array(ret_traj1)

        for i in range(0, len(traj2)-1, self.jump_steps):
            if self.mode == 'state_only':
                ret_traj2.append(traj2[i][0:self.state_dim])
            elif self.mode == 'state_pair':
                ret_traj2.append(np.concatenate([traj2[i][0:self.state_dim], traj2[i+1][0:self.state_dim]], axis=0))
            elif self.mode == 'state_action':
                ret_traj2.append(traj2[i])
            else:
                raise NotImplementedError
        ret_traj2 = np.array(ret_traj2)

        return torch.from_numpy(ret_traj1), rew1, torch.from_numpy(ret_traj2), rew2


