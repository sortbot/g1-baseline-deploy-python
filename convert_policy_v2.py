import torch
import torch.nn as nn

NUM_OBS = 96
HISTORY_LEN = 5

ckpt = torch.load('/home/ax/Desktop/第一轮训练/model_4999.pt', map_location='cpu', weights_only=False)

class PolicyWithHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(NUM_OBS * HISTORY_LEN, 512), nn.ELU(alpha=1.0),
            nn.Linear(512, 256), nn.ELU(alpha=1.0),
            nn.Linear(256, 128), nn.ELU(alpha=1.0),
            nn.Linear(128, 29),
        )
        self.history: torch.Tensor = torch.zeros(1, NUM_OBS * HISTORY_LEN)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.reshape(1, NUM_OBS)
        # 左移历史，追加新观测
        self.history = torch.cat([self.history[:, NUM_OBS:], obs], dim=1)
        return self.actor(self.history)

# 加载权重
model = PolicyWithHistory()
actor_state = {k: v for k, v in ckpt['model_state_dict'].items() if 'actor' in k}
model.load_state_dict(actor_state, strict=False)
model.eval()

# 用 script 导出（支持状态更新）
scripted = torch.jit.script(model)

# 验证：连续推理5次看输出是否变化
for i in range(5):
    test = torch.randn(1, NUM_OBS)
    out = scripted(test)
    print(f'Step {i}: input {test.shape} -> output {out.shape}, mean={out.mean().item():.4f}')

scripted.save('policy/g1/policy.pt')
print('Scripted policy saved!')
