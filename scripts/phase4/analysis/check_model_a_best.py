import torch

a_best = torch.load('checkpoints/phase4/model_a/best_checkpoint.pt', map_location='cpu')
a_100k = torch.load('checkpoints/phase4/model_a/checkpoint_step_12500.pt', map_location='cpu')
a_75k  = torch.load('checkpoints/phase4/model_a/checkpoint_step_9375.pt', map_location='cpu')

best_eq_100k = all(torch.equal(a_best['model_state_dict'][k], a_100k['model_state_dict'][k]) for k in a_best['model_state_dict'])
best_eq_75k  = all(torch.equal(a_best['model_state_dict'][k], a_75k['model_state_dict'][k])  for k in a_best['model_state_dict'])

print(f'ModelA best == 100k (step 12500): {best_eq_100k}')
print(f'ModelA best == 75k  (step 9375):  {best_eq_75k}')
print(f'ModelA best microbatch in ckpt: {a_best.get("microbatch")}')
print(f'ModelA best opt_step in ckpt: {a_best.get("opt_step")}')
print(f'ModelA best val_loss in ckpt: {a_best.get("val_loss")}')
print(f'ModelA best best_val_loss in ckpt: {a_best.get("best_val_loss")}')
print(f'All keys: {list(a_best.keys())}')
