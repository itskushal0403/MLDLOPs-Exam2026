(geomssl_env) [m25csa016@cn06 Question2_project]$ python3 train.py
Device  : cuda
GPU     : NVIDIA GeForce GTX 1080 Ti
Dataset : 1060 image-mask pairs
Mask format: RGB  → building color-map …
  Building color-map from 200 masks …
  Found 20 unique colors → mapped to 20 classes
Train: 848  |  Test: 212
DataParallel: 2 GPUs
Epoch 01/20 | Loss 1.5622/1.0767 | mIOU 0.1202/0.1531 | mDice 0.1445/0.1828                                                                                   
  ✓ Best saved (mIOU=0.1531)
Epoch 02/20 | Loss 0.8820/0.7825 | mIOU 0.1844/0.2046 | mDice 0.2185/0.2385                                                                                   
  ✓ Best saved (mIOU=0.2046)
Epoch 03/20 | Loss 0.6175/0.5367 | mIOU 0.2202/0.2317 | mDice 0.2585/0.2697                                                                                   
  ✓ Best saved (mIOU=0.2317)
Epoch 04/20 | Loss 0.4638/0.4343 | mIOU 0.2522/0.2903 | mDice 0.2972/0.3352                                                                                   
  ✓ Best saved (mIOU=0.2903)
Epoch 05/20 | Loss 0.3592/0.3217 | mIOU 0.3051/0.3331 | mDice 0.3561/0.3836                                                                                   
  ✓ Best saved (mIOU=0.3331)
Epoch 06/20 | Loss 0.2995/0.3119 | mIOU 0.3462/0.3398 | mDice 0.3967/0.3921                                                                                   
  ✓ Best saved (mIOU=0.3398)
Epoch 07/20 | Loss 0.2678/0.2642 | mIOU 0.3597/0.3660 | mDice 0.4118/0.4186                                                                                   
  ✓ Best saved (mIOU=0.3660)
Epoch 08/20 | Loss 0.2316/0.2109 | mIOU 0.3856/0.4089 | mDice 0.4381/0.4583                                                                                   
  ✓ Best saved (mIOU=0.4089)
Epoch 09/20 | Loss 0.1971/0.1955 | mIOU 0.4153/0.4224 | mDice 0.4642/0.4701                                                                                   
  ✓ Best saved (mIOU=0.4224)
Epoch 10/20 | Loss 0.1834/0.1736 | mIOU 0.4247/0.4294 | mDice 0.4722/0.4744                                                                                   
  ✓ Best saved (mIOU=0.4294)
Epoch 11/20 | Loss 0.1650/0.1625 | mIOU 0.4381/0.4346 | mDice 0.4825/0.4790                                                                                   
  ✓ Best saved (mIOU=0.4346)
Epoch 12/20 | Loss 0.1547/0.1595 | mIOU 0.4445/0.4400 | mDice 0.4873/0.4836                                                                                   
  ✓ Best saved (mIOU=0.4400)
Epoch 13/20 | Loss 0.1453/0.1455 | mIOU 0.4509/0.4503 | mDice 0.4946/0.4954                                                                                   
  ✓ Best saved (mIOU=0.4503)
Epoch 14/20 | Loss 0.1393/0.1413 | mIOU 0.4635/0.4737 | mDice 0.5124/0.5272                                                                                   
  ✓ Best saved (mIOU=0.4737)
Epoch 15/20 | Loss 0.1339/0.1342 | mIOU 0.4829/0.4909 | mDice 0.5355/0.5453                                                                                   
  ✓ Best saved (mIOU=0.4909)
Epoch 16/20 | Loss 0.1286/0.1331 | mIOU 0.4976/0.5025 | mDice 0.5503/0.5559                                                                                   
  ✓ Best saved (mIOU=0.5025)
Epoch 17/20 | Loss 0.1262/0.1318 | mIOU 0.5049/0.5044 | mDice 0.5572/0.5575                                                                                   
  ✓ Best saved (mIOU=0.5044)
Epoch 18/20 | Loss 0.1235/0.1283 | mIOU 0.5103/0.5104 | mDice 0.5617/0.5626                                                                                   
  ✓ Best saved (mIOU=0.5104)
Epoch 19/20 | Loss 0.1226/0.1273 | mIOU 0.5136/0.5108 | mDice 0.5646/0.5626                                                                                   
  ✓ Best saved (mIOU=0.5108)
Epoch 20/20 | Loss 0.1220/0.1267 | mIOU 0.5145/0.5130 | mDice 0.5654/0.5644                                                                                   
  ✓ Best saved (mIOU=0.5130)
                                                                                                                                                              
══════════════════════════════════════════════════════
  TEST  mIOU  = 0.5130
  TEST  mDice = 0.5644
══════════════════════════════════════════════════════

Plots saved.
  Saved 12 test samples → 'Question2/samples'

✅  All done!  Files saved in:  Question2/
    mIOU  = 0.5130
    mDice = 0.5644