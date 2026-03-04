# Train ASR-NeSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_pull.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_cut.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d1k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d2k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d3k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d6k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d7k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq2.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq3.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq4.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq5.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq6.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq7.yml --mode train

# Test ASR-NeSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_pull.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_cut.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d1k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d2k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d3k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d6k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d7k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq2.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq3.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq4.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq5.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq6.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq7.yml --mode test

# Demo ASR-NeSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_pull.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_cut.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d1k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d2k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d3k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d6k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d7k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq2.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq3.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq4.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq5.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq6.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_hamlyn_seq7.yml --mode demo

# Train EndoSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_pull.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_cut.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d1k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d2k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d3k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d6k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d7k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq2.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq3.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq4.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq5.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq6.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq7.yml --mode train

# Test EndoSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_pull.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_cut.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d1k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d2k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d3k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d6k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d7k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq2.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq3.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq4.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq5.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq6.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq7.yml --mode test

# Demo EndoSurf
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_pull.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_cut.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d1k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d2k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d3k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d6k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_d7k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq2.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq3.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq4.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq5.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq6.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurf.py --cfg configs/endosurf/baseline/base_hamlyn_seq7.yml --mode demo


# Train baseline EndoNeRF
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_pull.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_cut.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d1k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d2k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d3k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d6k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d7k1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq1.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq2.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq3.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq4.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq5.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq6.yml --mode train
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq7.yml --mode train

# Test baseline EndoNeRF
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_pull.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_cut.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d1k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d2k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d3k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d6k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d7k1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq1.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq2.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq3.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq4.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq5.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq6.yml --mode test
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq7.yml --mode test

# Demo baseline EndoNeRF
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_pull.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_cut.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d1k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d2k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d3k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d6k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_d7k1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq1.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq2.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq3.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq4.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq5.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq6.yml --mode demo
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endonerf.py --cfg configs/endonerf/baseline/base_hamlyn_seq7.yml --mode demo
