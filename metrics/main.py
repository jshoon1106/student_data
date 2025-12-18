import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from collections import Counter
import torch.nn.functional as F
import shutil 

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # metrics/
PROJECT_ROOT = os.path.dirname(BASE_DIR)              # student_data/

TRAIN_IMG_PATH = os.path.join(PROJECT_ROOT, "data", "TRAIN", "images")
TRAIN_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "TRAIN", "train.csv")
VAL_IMG_PATH = os.path.join(PROJECT_ROOT, "data", "VAL", "images")
VAL_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "VAL", "val.csv")
SAVE_PATH = os.path.join(BASE_DIR, "results", "generated.csv")
# 평가용 정답 파일 경로
REFERENCE_SAVE_PATH = os.path.join(BASE_DIR, "results", "reference.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "results", "model.pth")

# 하이퍼파라미터
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 4e-4 
EMBED_DIM = 256
HIDDEN_DIM = 512
ATTENTION_DIM = 256
ENCODER_DIM = 2048 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 결과 디렉토리 생성
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

# 단어 사전
class Vocabulary:
    def __init__(self, freq_threshold=2):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenizer_eng(text):
        return text.lower().replace('.', '').replace(',', '').split()

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        
        for sentence in sentence_list:
            for word in self.tokenizer_eng(sentence):
                frequencies[word] += 1
                
            if (idx % 1000 == 0):
                 pass 

        for word, count in frequencies.items():
            if count >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):
        tokenized_text = self.tokenizer_eng(text)
        return [
            self.stoi[token] if token in self.stoi else self.stoi["<UNK>"]
            for token in tokenized_text
        ]

# 데이터셋
class VLMDataset(Dataset):
    def __init__(self, img_dir, csv_file, vocab=None, transform=None, is_train=True):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.is_train = is_train
        
        # 학습 시 단어 사전 구축
        self.captions = self.df["caption"].tolist()
        self.imgs = self.df["filename"].tolist()
        
        self.vocab = vocab
        if self.is_train and self.vocab is None:
            self.vocab = Vocabulary(freq_threshold=2)
            self.vocab.build_vocabulary(self.captions)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        caption = self.captions[idx]
        img_id = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_id)
        
        image = Image.open(img_path).convert("RGB")
        
        if self.transform is not None:
            image = self.transform(image)
        
        if self.is_train:
            numericalized_caption = [self.vocab.stoi["<SOS>"]]
            numericalized_caption += self.vocab.numericalize(caption)
            numericalized_caption.append(self.vocab.stoi["<EOS>"])
            return image, torch.tensor(numericalized_caption)
        else:
            return image, img_id

class CollateFn:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0)
        
        # 학습 데이터 확인 (캡션 텐서 포함 여부)
        if isinstance(batch[0][1], torch.Tensor):
            targets = [item[1] for item in batch]
            targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=False, padding_value=self.pad_idx)
            return imgs, targets
        else:
            # 검증용 ID 리스트 반환
            ids = [item[1] for item in batch]
            return imgs, ids

# 모델: 인코더 (ResNet-101)
class EncoderCNN(nn.Module):
    def __init__(self):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        
        # 최적화: 사전 학습 가중치 고정 (Freeze)
        for param in resnet.parameters():
            param.requires_grad = False
            
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        
    def forward(self, images):
        features = self.resnet(images) # (Batch, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1) # (Batch, 7, 7, 2048)
        features = features.view(features.size(0), -1, features.size(-1)) # (Batch, 49, 2048)
        return features

# 모델: 어텐션
class Attention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        att1 = self.encoder_att(encoder_out) 
        att2 = self.decoder_att(decoder_hidden) 
        
        combined_att = self.relu(att1 + att2.unsqueeze(1))
        
        attention_score = self.full_att(combined_att) 
        alpha = self.softmax(attention_score) 
        
        attention_weighted_encoding = (encoder_out * alpha).sum(dim=1) 
        
        return attention_weighted_encoding, alpha

# 모델: 디코더 (LSTM + 어텐션)
class DecoderRNN(nn.Module):
    def __init__(self, embed_dim, attention_dim, encoder_dim, decoder_dim, vocab_size, dropout=0.3):
        super(DecoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim) 
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, encoder_out):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, features, captions):
        # 캡션 형태: (시퀀스 길이, 배치 크기)
        
        batch_size = features.size(0)
        h, c = self.init_hidden_state(features)
        
        seq_len = captions.size(0)
        
        predictions = torch.zeros(batch_size, seq_len, self.vocab_size).to(DEVICE)
        alphas = torch.zeros(batch_size, seq_len, features.size(1)).to(DEVICE)
        
        embeddings = self.embedding(captions) # (시퀀스, 배치, 임베딩 차원)
        
        for t in range(seq_len):
            attention_weighted_encoding, alpha = self.attention(features, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding
            
            lstm_input = torch.cat((embeddings[t], attention_weighted_encoding), dim=1)
            
            h, c = self.lstm_cell(lstm_input, (h, c))
            
            output = self.fc(self.dropout(h))
            
            predictions[:, t, :] = output
            alphas[:, t, :] = alpha.squeeze(2)
            
        return predictions, alphas

    def generate_caption(self, features, vocab, max_len=30, beam_size=3, alpha=0.7):
        k = beam_size
        # (k, 49, 2048)로 확장
        encoder_out = features.expand(k, -1, -1)
        h, c = self.init_hidden_state(features)
        h, c = h.expand(k, -1), c.expand(k, -1)

        # 시작 토큰 및 점수 초기화
        seqs = torch.tensor([[vocab.stoi["<SOS>"]]] * k, dtype=torch.long).to(DEVICE)
        top_k_scores = torch.zeros(k, 1).to(DEVICE)
        top_k_scores[1:] = -float('inf') # 첫 스텝에선 0번 빔만 유효
        # 완료된 문장을 저장할 리스트: (문장_리스트, 정규화된_점수)
        complete_seqs = []

        for step in range(max_len):
            embeddings = self.embedding(seqs[:, -1])
            att_enc, _ = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            
            lstm_input = torch.cat((embeddings, gate * att_enc), dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))
            
            # (k, vocab) 확률 계산
            log_probs = F.log_softmax(self.fc(h), dim=1)
            scores = top_k_scores + log_probs
            
            # 빔 탐색 (첫 스텝은 0번 빔만 고려)
            if seqs.size(1) == 1: scores = scores[0] 
            else: scores = scores.view(-1)
                
            top_k_scores, top_k_inds = scores.topk(k, 0, True, True)
            
            # 인덱스 변환 및 시퀀스 업데이트
            prev_inds = top_k_inds // len(vocab) if seqs.size(1) > 1 else torch.zeros(k, dtype=torch.long).to(DEVICE)
            next_inds = top_k_inds % len(vocab)
            # 점수 차원 맞춤
            top_k_scores = top_k_scores.view(k, 1)
            
            seqs = torch.cat([seqs[prev_inds], next_inds.unsqueeze(1)], dim=1)
            h, c = h[prev_inds], c[prev_inds]
            encoder_out = encoder_out[prev_inds]
            eos_idx = vocab.stoi["<EOS>"] # 각 빔을 검사하여 EOS면 저장하고 점수를 없앰

            for i in range(k):
                if seqs[i, -1].item() == eos_idx:
                    # 길이 패널티 적용하여 저장
                    length = step + 1
                    norm_score = top_k_scores[i].item() / (length ** alpha)
                    
                    # 문자열 변환 후 저장 (SOS, EOS 제외)
                    sent_ids = seqs[i].tolist()
                    sent = [vocab.itos[idx] for idx in sent_ids if vocab.itos[idx] not in ["<SOS>", "<EOS>"]]
                    complete_seqs.append((sent, norm_score))
                    
                    # 해당 빔은 완료되었으므로 점수를 -inf로 만들어 자연 도태시킴
                    top_k_scores[i] = -float('inf')

            # 모든 빔이 완료(EOS)되어 점수가 -inf가 되면 종료
            if (top_k_scores == -float('inf')).all():
                break

        # 완료된 문장이 없으면(max_len 도달) 현재 1등 반환
        if not complete_seqs:
            best_beam_idx = torch.argmax(top_k_scores).item()
            length = seqs.size(1)
            norm_score = top_k_scores[best_beam_idx].item() / (length ** alpha)
            sent = [vocab.itos[idx.item()] for idx in seqs[best_beam_idx] if vocab.itos[idx.item()] not in ["<SOS>", "<EOS>"]]
            complete_seqs.append((sent, norm_score))

        # 점수가 가장 높은 문장 선택
        complete_seqs.sort(key=lambda x: x[1], reverse=True)
        return complete_seqs[0][0]

class VLM(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, captions):
        features = self.encoder(images)
        outputs, alphas = self.decoder(features, captions)
        return outputs, alphas

# 학습 및 추론 함수
def train_model(model, loader, criterion, optimizer, vocab_size):
    model.train()
    total_loss = 0
    
    for idx, (imgs, captions) in enumerate(loader):
        imgs = imgs.to(DEVICE)
        captions = captions.to(DEVICE) # (시퀀스, 배치)
        
        optimizer.zero_grad()
        
        # 입력/타겟 분리
        targets = captions[1:]      # word1 ... <EOS>
        decoder_inputs = captions[:-1] # <SOS> ... wordN
        
        outputs, _ = model(imgs, decoder_inputs) 
        # 출력: (배치, 시퀀스, 단어장)
        
        # 중요: 차원 정렬 (배치 우선)
        targets = targets.permute(1, 0) # (배치, 시퀀스)
        
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if idx % 100 == 0:
            print(f"Batch {idx}/{len(loader)} Loss: {loss.item():.4f}")
            
    return total_loss / len(loader)

def generate_captions(model, val_loader, vocab):
    model.eval()
    results = []
    
    print(f"Generating captions for {len(val_loader.dataset)} images...")
    
    with torch.no_grad():
        for idx, (imgs, img_ids) in enumerate(val_loader):
            imgs = imgs.to(DEVICE)
            features = model.encoder(imgs)
            
            for i in range(imgs.size(0)):
                single_feature = features[i].unsqueeze(0)
                generated_tokens = model.decoder.generate_caption(single_feature, vocab)
                
                if "<EOS>" in generated_tokens:
                    generated_tokens.remove("<EOS>")
                    
                caption = " ".join(generated_tokens)
                results.append({"filename": img_ids[i], "caption": caption})
                
            if idx % 50 == 0:
                print(f"Processed {idx * val_loader.batch_size} images...")

    df = pd.DataFrame(results)
    df.to_csv(SAVE_PATH, index=False, encoding="utf-8-sig")
    print(f"Results saved to {SAVE_PATH}")

# 메인 실행
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    
    # 1. 전처리 설정 [개선됨]
    transform = transforms.Compose([
        transforms.Resize(256),         # 짧은 변 256
        transforms.CenterCrop(224),     # 중앙 크롭 224
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    
    # 2. 데이터셋 로드
    print("Loading Dataset...")
    train_dataset = VLMDataset(TRAIN_IMG_PATH, TRAIN_CSV_PATH, transform=transform, is_train=True)
    vocab = train_dataset.vocab
    pad_idx = vocab.stoi["<PAD>"]
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=0, 
        collate_fn=CollateFn(pad_idx=pad_idx)
    )
    
    # 검증 데이터셋 로드
    if os.path.exists(VAL_CSV_PATH):
        val_dataset = VLMDataset(VAL_IMG_PATH, VAL_CSV_PATH, vocab=vocab, transform=transform, is_train=False)
    else:
        print(f"Warning: {VAL_CSV_PATH} not found. Creating a dummy list from {VAL_IMG_PATH}")
        val_files = os.listdir(VAL_IMG_PATH)
        dummy_df = pd.DataFrame({'filename': val_files, 'caption': [''] * len(val_files)})
        dummy_csv_path = os.path.join(BASE_DIR, "temp_val.csv")
        dummy_df.to_csv(dummy_csv_path, index=False)
        val_dataset = VLMDataset(VAL_IMG_PATH, dummy_csv_path, vocab=vocab, transform=transform, is_train=False)

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=CollateFn(pad_idx=pad_idx)
    )

    # 3. 모델 초기화
    print("Initializing Model...")
    encoder = EncoderCNN().to(DEVICE)
    decoder = DecoderRNN(
        embed_dim=EMBED_DIM, 
        attention_dim=ATTENTION_DIM, 
        encoder_dim=ENCODER_DIM, 
        decoder_dim=HIDDEN_DIM, 
        vocab_size=len(vocab)
    ).to(DEVICE)
    
    model = VLM(encoder, decoder).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi["<PAD>"])
    # 학습 가능한 파라미터만 업데이트
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    
    # 4. 학습 시작
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"Loading pre-trained model from {MODEL_SAVE_PATH}...")
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    else:
        print("No saved model found! Starting Training...")
        for epoch in range(EPOCHS):
            loss = train_model(model, train_loader, criterion, optimizer, len(vocab))
            print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {loss:.4f}")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("Training Complete.")
    
    # 5. 추론 (캡션 생성)
    print("Generating Captions for Validation Set...")
    generate_captions(model, val_loader, vocab)
    
    # 평가를 위해 정답 파일 복사
    if os.path.exists(VAL_CSV_PATH):
        print(f"Copying reference file {VAL_CSV_PATH} to {REFERENCE_SAVE_PATH}...")
        shutil.copy(VAL_CSV_PATH, REFERENCE_SAVE_PATH)
    else:
        print("Warning: Validation CSV not found, cannot create reference.csv for evaluation.")
    
    # 6. 평가 스크립트 실행
    print("Running Evaluation Script...")
    try:
        os.system(f"python {os.path.join(BASE_DIR, 'compute_metrics.py')}")
    except Exception as e:
        print(f"Error running evaluation: {e}")