# -*- coding: utf-8 -*-
"""퀴즈 HTML에서 문항을 추출해 수업내용 페이지가 읽을 데이터 파일을 만든다."""
import io, json, re, collections, sys

def extract(path):
    s = io.open(path, encoding='utf-8').read()
    m = re.search(r'const QUESTIONS = (\[.*?\]);', s, re.S)
    return json.loads(m.group(1))

# 주차별 핵심 개념 후보 — 실제 문항에서 다뤄진 것만 살아남는다.
TERMS = {
 'ml-w01': [
   '판별 모델','생성 모델','생성형 AI','확률 분포','샘플링','GAN','확산','Diffusion','오토인코더',
   'text-to-image','image-to-image','AI 휴먼','블렌디드','플립러닝','PBL','출석','중간시험','기말시험','프로젝트',
   '지도학습','비지도학습','강화학습','딥러닝','머신러닝','인공지능','신경망','CNN','객체 검출','시멘틱 분할',
   '훈련','검증','테스트','과적합','일반화',
 ],
 'ml-w02': [
   '벡터','스칼라','n벡터','전치','스칼라 곱','벡터 덧셈','방향','크기',
   '훈련 데이터','특징벡터','레이블','관측','이진분류',
   '노름','내적','사잇각','코사인','초평면','결정 경계',
   '행렬','행렬 곱','교환 법칙','역행렬','단위 행렬','텐서','선형 결합','선형 종속','선형 독립','선형 변환',
   '도함수','미분','편미분','기울기','Gradient','임계점','극소점','경사','연쇄 법칙',
   '확률 변수','확률 분포','확률 질량 함수','확률 밀도 함수','기대값','분산','결합 확률','주변 확률','조건부 확률',
   '베이즈','가우시안','정규 분포','이산','연속',
   'Numpy','배열','ndim','shape','reshape','arange','인덱싱','슬라이싱','축','axis','브로드캐스팅','concatenate','stack','transpose',
 ],
 'ml-w03': [
   '회귀','분류','세그멘테이션','예측','집값',
   '독립 변수','종속 변수','입력 변수','출력 변수','특징 벡터','데이터셋','지도학습','스칼라',
   '상관관계','인과관계','해적','학습 과정','훈련 데이터',
   '단순 선형 회귀','파라미터','매개변수','가중치','절편','기울기',
   '손실함수','손실 함수','비용 함수','Cost function','MSE','MAE','평균 제곱 오차','평균 절대 오차','argmin','등고선','Minimum','최솟값',
   '경사하강법','Gradient','학습률','Learning rate','초기화','초기값','편미분','접선','발산','수렴','종료조건',
   '다중 선형 회귀','매핑 함수','x_i0','내적','바이어스','w_j',
 ],
 'nlp-w04': [
   '분석 계층','오류 전파','Garbage In','규칙 기반',
   '정형 데이터','비정형 데이터','구조적 노이즈','인코딩','mojibake','PDF','HTML','BeautifulSoup','파이프라인',
   '정제','정규표현식','치환','<URL>','정규화','NFC','NFD','NFKC','case folding','대소문자','반복 문자',
   '토큰화','축약형','교착어','어절','불용어','Stemming','Lemmatization','Porter','어간 추출','표제어 추출',
   '띄어쓰기','n-gram','음절','sequence labeling','Bi-LSTM','CRF','Kiwi','PyKoSpacing',
   '삽입','생략','대체','전치','편집 거리','Levenshtein','Damerau','동적 계획법','non-word','real-word',
   '잡음 채널','오타 모델','언어 모델','사전 확률','acress','서브워드','BPE','WordPiece','SentencePiece','OOV','<UNK>',
   '형태소','자립 형태소','의존 형태소','실질 형태소','형식 형태소','원형 복원','불규칙','후보 선택','감기는',
   'KoNLPy','Okt','Komoran','Hannanum','Kkma','Mecab','사용자 사전',
   '품사','체언','용언','수식언','독립언','관계언','조사','태그셋','세종','Penn Treebank','UPOS','NNG','JKS','JKO',
   '품사 태깅','중의성','Brill','제약 문법','HMM','방출 확률','전이 확률','비터비','Viterbi','BERT',
   '구문 분석','구구조','의존 문법','구성소','지배소','의존소','CFG','문맥 자유 문법','비단말','단말','시작 기호',
   '구문 중의성','부착 중의성','등위 접속','카탈란','하향식','상향식','차트 파싱','CYK','Earley',
   'PCFG','트리뱅크','inside-outside','Lexicalized','F1','전이 기반','그래프 기반','SHIFT','LEFT-ARC','빔 서치','동적 오라클',
   '단일 지배소','비순환','연결성','사영성','head-final','MST','Chu-Liu','Biaffine',
   '의미 분석','Colorless','어휘적 중의성','구조적 중의성','화용적 중의성','다의어','동음이의어','상호참조',
   'WSD','sense inventory','WordNet','synset','KorLex','Lesk','gloss','지도학습','Yarowsky','의미 유도',
   '정적 임베딩','문맥 임베딩','Word2Vec','GloVe','ELMo','GlossBERT','분포 가설','Firth',
   '의미역','행동주','피동주','경험자','수혜자','도구','출처','도달점','수의적','필수','theta-criterion','의미역 기준',
   'SRL','술어','논항','PropBank','FrameNet','ARG0','BIO',
   '논리식','AMR','분산 표현','Sentence-BERT','RAG','의미 검색',
 ],
 'nlp-w05': [
   '단어 표현','임베딩','수치화','어휘 사전','벡터','희소','조밀','차원의 저주','직교','원-핫','One-hot','인덱스',
   'Bag of Words','BoW','DTM','문서 단어 행렬','빈도','순서','CountVectorizer','fit_transform','transform','데이터 누수',
   'N-gram','유니그램','바이그램','트라이그램','ngram_range','min_df','max_features','과적합',
   'TF','DF','IDF','TF-IDF','smooth_idf','로그','L2 정규화','sublinear_tf','TfidfVectorizer','불용어','max_df','OOV',
   '분산 표현','분포 가설','Word2Vec','CBOW','Skip-gram','GloVe','FastText','BERT','조밀 벡터',
   '텍스트 분류','이진 분류','다중 범주','다중 레이블','스팸','감정 분류','뉴스','품사','개체명',
   '지도 학습','비지도 학습','군집화','K-means','DBSCAN','LDA','실루엣','라벨','레이블링',
   'EDA','탐색적 자료 분석','정제','토큰화','정규화','패딩','벡터 표상화','train_test_split','stratify','층화',
   '나이브 베이즈','베이즈','독립 가정','스무딩','로지스틱 회귀','시그모이드','가중치','해석력','랜덤 포레스트','의사결정 트리','배깅','부스팅','SVM','신경망',
   '혼동 행렬','TP','TN','FP','FN','정확도','정밀도','재현율','F1','조화 평균','클래스 불균형','교차 검증','K-겹','규제',
   '워드 팝콘','IMDB','캐글','교착어','형태소 분석기','KoNLPy','Okt','Mecab','Kiwi','어간 추출',
   '텍스트 유사도','자카드','교집합','합집합','코사인','내적','각도','유클리디언','맨해튼','거리','L1 정규화',
   'Quora','중복 질문','XGBoost','앙상블','검색 엔진','추천','표절','임계값','Sentence-BERT','하이브리드',
 ],
 'ml-w05': [
   '퍼셉트론','로지스틱 회귀','이진 분류','결정 경계','사후 확률','로그 오즈','선형 판별','가중합','시그모이드',
   '노드','에지','가중치','바이어스','특징 벡터','목표값','파라미터','초평면','법선 벡터','절편',
   '활성화 함수','부호 함수','계단 함수','항등 함수','ReLU','GELU','SwiGLU','순전파','벡터화','기울기 소실',
   '학습률','경사 하강','손실 함수','교차 엔트로피','MSE','오분류','갱신','Rosenblatt','SGD','배치','온라인','미니배치',
   '수렴','마진','Novikoff','볼록','SVM','암묵적 편향','VC 차원','일반화','정규 방정식','편미분',
   '논리 게이트','진리표','AND','OR','XOR','NAND','선형 분리','Minsky','은닉층','다층 퍼셉트론','MLP','역전파','보편 근사',
   'LLM','토큰','다음 토큰','확률 분포','softmax','트랜스포머','어텐션','FFN','멀티헤드','규모의 법칙','파운데이션 모델',
   '사전학습','미세조정','명령어 튜닝','SFT','정렬','RLHF','DPO','보상 모델','강화 학습','PPO',
   '환각','RAG','검색','지식 베이스','출처','에이전트','도구 호출','멀티모달','사고 사슬',
 ],
 'nlp-w06': [
   '요약','자동 요약','압축률','추출적','추상적','생성적','일반적 요약','도메인','쿼리 기반','단일 문서','다중 문서',
   '단어 빈도','불용어','TF-IDF','문장 유사도','코사인','유사도 행렬','클러스터링',
   'seq2seq','시퀀스 투 시퀀스','인코더','디코더','문맥 벡터','정보 병목','어텐션','트랜스포머','BART','T5','PEGASUS','환각',
   'TextRank','PageRank','감쇠 계수','damping','그래프','인접 행렬','GloVe','문장 벡터','비지도','networkx','멱승법',
   'ROUGE','ROUGE-1','ROUGE-2','ROUGE-L','LCS','재현율','정밀도','F1','BLEU','METEOR','BERTScore','내재적','외재적','사실성',
   '마르코프','마르코프 체인','상태 전이','전이 확률','언어 모델','연쇄 법칙','n-gram','바이그램','트라이그램','희소성',
   'NNLM','RNN','LSTM','GRU','GPT','자기회귀','서브워드','BPE','SentencePiece',
   '디코딩','그리디','빔 탐색','temperature','top-k','top-p','nucleus','반복','편향',
   '인코딩','ASCII','UTF-8','문자 수준','위치 기반','원핫','어휘 크기','희소 벡터','차원',
   'BoW','문서 벡터','임베딩','단어 임베딩','분포 가설','Word2Vec','CBOW','Skip-gram','윈도우','네거티브 샘플링','서브샘플링',
   'FastText','OOV','전이 학습','유추','Doc2Vec','SBERT','정적 임베딩','문맥 임베딩','ELMo','BERT','다의어',
 ],
 'ml-w14': [
   '객체 검출','사물 탐지','Object detection','이미지 분류','경계 박스','bounding box','중심점','자율주행','보행자','로봇','보안',
   '영역 제안','region proposal','ROI','Region of interest','물체 존재 확신도','objectness','선택적 탐색','selective search','선택적 탐지',
   '특징 추출','소프트맥스','비 최대 억제','non-maximum suppression','NMS','신뢰 임계값','confidence threshold','중첩률','NMS 임계값',
   'mAP','PR curve','IOU','IoU','FPS','초당 프레임 수','auc',
   'R-CNN','Ross Girshick','Fast R-CNN','Faster R-CNN','ROI 추출기','특징 추출 모듈','분류 모듈','위치 특정 모듈','서포트 벡터 머신','SVM',
   '경계 박스 회귀','bounding-box regressor','미세 조정','ROI 풀링','최대 풀링','전결합층','multi-task loss','다중 과업 손실','K+1','배경',
   'RPN','영역 제안 신경망','앵커 박스','2k','4k','분류 로스','위치 로스','회귀 로스','PASCAL','2 stage','2단계 탐지기',
   '단일 단계','Single-shot detector','SSD','YOLO','피드 포워드','VGG16','다중 스케일 특징층','DataGenerator','build_model','조기 종료','체크포인트','학습률 감쇠',
   '생성형 AI','MIDJOURNEY','DALL-E 2','STABLEDIFFUSION','챗봇','자연어 처리','규칙 기반','1980년대','형식 언어','코퍼스','Corpus','말뭉치',
   '단어 임베딩','Word embedding','정수 인코딩','임베딩 층','밀집 벡터','dense vector','Lookup Table','룩업 테이블','1,918',
   '기계 번역','구글 번역기','파파고','기사 요약','음성 인식','STT','시리','빅스비','Alexa','스팸 필터',
   'GPT','GPT-2','transformer','15억','40GB','8백만','다음 단어','LLM','LLMs','거대 언어 모델','Llama3','Llama 3','지도 학습','A → B',
   'GERD','Sparkles','작문 파트너','웹 검색','학습정리',
 ],
 'ml-w13': [
   '생성 모델','생성모델','결정론적','GAN','적대적 훈련','adversarial','생성자','판별자','generator','discriminator','무작위 노이즈','노이즈',
   '위조지폐범','경찰','CNN','1차원','업샘플링','다운 샘플링','UpSampling2D','풀링','시그모이드','sigmoid','LeakyReLU','Dropout','Dense','Reshape',
   '지도 학습','통합 신경망','가중치 고정','trainable','역전파','binary_crossentropy','이진 교차 엔트로피','Adam','train_on_batch','predict',
   '제로섬','미니맥스','maximizer','minimizer','가치 함수','V(D, G)','D(G(z))','log D(x)','로그','벌점',
   '인셉션 점수','FID','프레셰','다변량 가우시안','다양성','StackGAN','저해상도','고해상도','이미지-이미지 번역','Image-to-Image','초해상도',
   '패션 MNIST','fashion_mnist','127.5','[-1, 1]','expand_dims','(7, 7, 128)','7×7','28×28','beta_1','0.0002','np.ones','np.zeros','randint','d_loss','g_loss','save_interval','에포크',
 ],
 'ml-w12': [
   '세그멘테이션','인스턴스','의미론적','Semantic','Object Detection','경계 상자','레이블 맵','label map',
   '인코더','디코더','잠재 공간','오토인코더','Auto-encoder','병목','비지도 학습','자기 지도 학습','깊이 회귀',
   '노이즈 제거','super-resolution','업스케일링','binary_crossentropy',
   '전치 합성곱','디컨볼루션','transposed','보폭','패딩','언풀링','풀링 마스크','최대 풀링','팽창','atrous','팽창률','수용 영역',
   'FCN','VGG-16','1×1','FCN-8s','include_top','block3_pool','Conv2DTranspose','add','U-Net','스킵 연결','연결','컨텍스트','위치 정보',
   'H×W×N','교차 엔트로피','sparse_categorical_crossentropy','Cityscapes','argmax','adam','클래스 불균형','IOU','IoU','DICE','Dice','dice_loss','softmax','one_hot',
   '모폴로지','침식','Mask R-CNN','Faster R-CNN','이진 마스크','SegNet','DeepLab','CRF','score map','RefiNet','PSPNet','피라미드','대형 커널',
   'DeepLabV3','Batch normalization','캐스케이드','Fine-grain','Focal loss','L1',
 ],
 'ml-w11': [
   '이미지 분류','예측','카테고리','CNN','Convolution','Pool','불변하는 특징','Fully Connected','Feature extraction','Classification',
   '컬러 이미지','gray scale','깊이','RGB','3차원','커널','필터','특징 맵','Feature map','CIFAR-10','32by32',
   'load_data','정규화','원-핫 인코딩','one-hot','to_categorical','np.unique','훈련 데이터','검증 데이터','테스트 데이터','x_valid',
   'AlexNet','Conv2D','MaxPooling2D','Dropout','Flatten','Dense','softmax','input_shape','528,054','Output 사이즈',
   '손실 함수','최적화 알고리즘','평가지표','categorical_crossentropy','rmsprop','metrics','fit','batch_size','epochs','ModelCheckpoint','save_best_only',
   'val_loss','val_acc','load_weights','evaluate','score',
   'VGGNet','VGG16','ILSVRC','3by3','ResNet','Skip connect','기울기 소실','1by1','Identity block','Conv block','Inception','Inception module','concatenate',
   'DenseNet','Dense block','transition_block','MobileNet','Depthwise Convolution','Pointwise Convolution','Depthwise Separable Convolution',
   'EfficientNet','Compound Scaling','grid search','ViT',
   'Confusion matrix','Top 1 Accuracy','Top 5 Accuracy','Sensitivity','Specificity','AUC','ROC','임계 값',
   'Cifar 100','Image Net','MNIST','Fashion MNIST','SVHN','STL-10','CoAtNet-7','ViT-G/14','SwinV2-G',
 ],
 'ml-w10': [
   '다층 퍼셉트론','MLP','합성곱 신경망','CNN','가중치','편향','하이퍼파라미터','오차 함수','활성화 함수','최적화','경사 하강법','순방향','손실 함수',
   '입력층','은닉층','출력층','행렬','0~255','1차원 벡터','이미지 벡터 변환','flattening','Flatten','784','input_shape','Dense','소프트맥스','softmax','클래스 수',
   'Param #','파라미터 수','401,920','262,656','5,130','669,706','공간적 특징','픽셀 간의 관계',
   '특징 맵','feature map','특징 추출','분류','예측','전결합층','Fully connected','모서리','직선','깊이','발화',
   '합성곱층','풀링층','확대경','합성곱 필터','커널','kernel','수용 영역','receptive field','무작위','활성화 맵','filters','Conv2D',
   '커널 크기','스트라이드','stride','패딩','제로 패딩','zero-padding','풀링','최대 풀링','max pooling','다운 샘플링','MaxPooling2D',
   'batch_size','None','channels','Output-shape','CONV_1','POOL_1','CONV_2','POOL_2','3136',
 ],
 'ml-w09': [
   '비지도학습','비지도 학습','라벨','특징 벡터','패턴','군집화','군집','유사도','유클리디안','맨하탄','코사인',
   'K-평균','k-평균','계층적 군집화','덴드로그램','DBSCAN','밀도','분리형','초매개변수',
   '중심점','Centroid','초기 중심점','종료조건','평균 벡터','오차제곱합','SSE',
   '의사결정나무','타이타닉','if-else','뿌리노드','부모노드','자식노드','형제노드','잎노드','엣지','높이','아키네이터',
   '분할 속성','엔트로피','샤논','정보량','불확실성','정보이득','ID3','탐욕적','탑다운','성장','회귀나무',
   '인공지능','머신러닝','딥러닝','강화학습','지도 학습','Training data','Validation data','Test data',
   'Convolution','Normalization','Pooling','Activation','Loss function','Adam','Regularization',
   'Epoch','Seed','Learning rate','Batch','과적합','Overfitting','Underfitting','텐서플로','파이토치','코랩','Colab','아나콘다','conda','어노테이션',
 ],
 'nlp-w14': [
   '질의 응답','Question & Answering','검색','Information Retrieval','추출형','생성형','선택형','폐쇄형','개방형','독해형','검색 기반',
   'error propagation','오류 누적','End-to-End','분산 표현','블랙박스','feature engineering',
   '샴 네트워크','Siamese','가중치 공유','paraphrase','코사인 유사도','element-wise','랭킹','어텐션','Bi-LSTM','pooling',
   'Compare-Aggregate','BiMPM','Word Representation','Context Representation','Matching','Aggregation','Prediction','multi-perspective',
   'BERT','[CLS]','[SEP]','start','end','span','SQuAD','KorQuAD','정답 없음','EM','Exact Match','F1','정밀도','재현율',
   'VQA','시각 질의 응답','이미지 캡셔닝','개방형','다지선다형','Fine-grained recognition','Object detection','Activity recognition','Knowledge base reasoning','Commonsense reasoning',
   'CNN','VGG','word2vec','MLP','Softmax','co-attention','AlexNet','GloVe','이진 분류',
   '기계 번역','RBMT','SMT','NMT','번역 모델','언어 모델','alignment','Phrase-based','GNMT','Papago','mBART','NLLB',
   'Sequence to Sequence','Seq2Seq','인코더','디코더','Parallel Corpus','병렬 코퍼스','교사 강요','Teacher Forcing','<sos>','<eos>','문맥 벡터','OOV','병렬화',
   'hidden state','Score','Alignment','Context','Output','Luong','Bahdanau','dot-product','additive',
   '트랜스포머','Transformer','Attention Is All You Need','Self-Attention','Multi-Head Attention','Positional Encoding','Masked Self-Attention','Encoder-Decoder Attention','Add & Layer Norm','Feed Forward',
   'Scaled Dot-Product','d_k','BLEU','n-gram','Brevity Penalty','BP','clipping','METEOR','chrF','BERTScore','COMET',
   '희소','sparsity','순환 신경망','LSTM','BPE','서브워드','체크포인트',
   'Greedy Search','Beam Search','Temperature','Top-k','Top-p','Nucleus','GPT','GPT-2','환각','hallucination','스케일링 법칙','Scaling Law',
   'Colab','TensorFlow','Keras','과제',
 ],
 'nlp-w13': [
   '시퀀스 레이블링','자질','형태소 분석','품사 태깅','형태소','어근','접사','어절','교착어','세종 품사 태그','NNG','NNP','NR','JKO','JKS','VV','VA','EFN',
   'KoNLPy','한나눔','꼬꼬마','코모란','Mecab','Okt','Twitter','Korean POS tag comparison chart','태그셋','사용자 사전',
   'HMM','은닉 상태','마르코프','관측 독립','CRF','미등록어','OOV','자질 템플릿','이산 기호','분산 표현',
   '세종 말뭉치','21세기 세종계획','형태 분석 말뭉치','국립국어원','FFNN','argmax','Sequence-to-sequence','seq2seq','음절','CNN','Maxpooling',
   'Bi-LSTM-CRF','Bi-LSTM','전이 행렬','전이 점수','방출 점수','log-sum-exp','Viterbi','softmax',
   '의미역','구문 분석','술어','논항','BERT','멀티 헤드 어텐션','WordPiece','세그먼트 임베딩','포지션 임베딩','MLM','NSP','LSTM-CRF',
   '중의성 해소','맥락 벡터','양방향 순환신경망','BERT-kNN','kNN','gloss','BEM','ESCHER','ConSeC','Context','Gloss','Memory','Scoring','Glove',
   '개체명 인식','NER','BIO','BIOES','개체 단위 F1','seqeval','Word2vec','단어 임베딩','PTB',
   'KoBERT','KoELECTRA','KLUE-RoBERTa','토큰 분류','미세조정','nested NER','few-shot',
   'Lesk','WordNet','compute_overlap','word_tokenize','pos_tag','ne_chunk','allennlp','bert-base-srl','CoNLL-2003','B-ORG','B-MISC','패딩','mask_zero','TimeDistributed','one-hot',
 ],
 'nlp-w12': [
   '순차 데이터','순서 의존성','가변 길이','장기 의존성','MLP','RNN','순환 신경망','은닉 상태','h(0)','tanh','softmax','W_x','W_h','가중치 공유','펼친','one-to-many','many-to-one','many-to-many','동기','비동기','이미지 캡셔닝','감정 분류','품사 태깅','기계 번역','토큰화','정수 인코딩','임베딩','패딩','post-padding','마스킹','mask_zero','BPTT','Truncated BPTT','잘라낸','maxlen','야코비','기울기 소실','기울기 폭주','클리핑','gradient clipping','NaN','Bengio','게이트','시그모이드','LSTM','Hochreiter','Gers','셀 상태','망각 게이트','입력 게이트','출력 게이트','후보값','덧셈','4 배','GRU','Cho','리셋 게이트','업데이트 게이트','경량화','3 배','심층','return_sequences','양방향','bidirectional','Embedding','input_dim','Seq2Seq','순차열 대 순차열','문서 요약','대화 시스템','음성 인식','인코더','디코더','Sutskever','문맥 벡터','return_state','initial_state','<sos>','<eos>','Teacher forcing','교사 강요','노출 편향','Scheduled sampling','그리디','빔 서치','beam','길이 정규화','병목','BLEU','주의 메커니즘','어텐션','Bahdanau','Luong','스코어','정렬 가중치','가중합','dot','general','concat','정렬 행렬','히트맵','Query','Key','Value','Scaled dot-product','셀프 어텐션','self-attention','Transformer','Vaswani','병렬',
 ],
 'nlp-w11': [
   '규칙 기반','통계 기반','신경망 기반','특징 공학','표현 학습','퍼셉트론','XOR','다층 퍼셉트론','MLP','심층 신경망','은닉층','순전파','활성화 함수','ReLU','Sigmoid','Tanh',
   '손실 함수','MSE','교차 엔트로피','소프트맥스','역전파','연쇄법칙','경사하강법','학습률','SGD','Momentum','AdaGrad','RMSProp','Adam','배치 크기','iteration','에폭','검증','과적합','과소적합','학습 곡선',
   '규제','데이터 증강','가중치 감쇠','드롭아웃','조기 종료','배치 정규화','단어집','<UNK>','원핫','차원의 저주','분산 표현','밀집 벡터','시소러스','WordNet','통계 기반','추론 기반',
   '분포 가설','맥락','윈도우 크기','동시발생 행렬','PMI','PPMI','SVD','word2vec','CBOW','Skip-gram','대리 과제','타깃','W_in','W_out','은닉층','Embedding 계층','네거티브 샘플링','0.75','서브샘플링',
   'min_count','sg=1','gensim','코사인 유사도','유추','king','t-SNE','PCA','교착어','형태소 분석','서브워드','BPE','WordPiece','GloVe','FastText','OOV','문맥 임베딩',
   'CNN','지역 수용 영역','파라미터 공유','이동 등가성','이동 불변성','합성곱','커널','필터','수용 영역','특징 맵','스트라이드','패딩','제로 패딩','same','valid','풀링','최대 풀링','Flatten','전결합',
   '1차원 합성곱','Conv1D','n-gram','Text-CNN','Kim','전역 최대 풀링','GlobalMaxPooling1D','미세 조정','trainable','RNN','Transformer','파이프라인','코랩','IMDB',
 ],
 'nlp-w10': [
   '토픽 모델링','토픽','잠재','비지도 학습','문서-단어 행렬','DTM','BoW','단어 모음','TF-IDF','IDF','LSA','LSI','SVD','특이값','Truncated SVD',
   'LDA','디리클레','생성 모형','α','β','Gibbs','깁스 샘플링','변분 추론','혼란도','Perplexity','응집도','Coherence','pyLDAvis','gensim','KoNLPy','교착어',
   '감성 분석','감성','극성','polarity','강도','주관성','능동성','어조','ABSA','속성 기반','TextBlob','VADER','NSMC','value_counts','N-gram','ngram_range',
   '정확도','정밀도','재현율','F1','혼동 행렬','부정 표현','반어','도메인 의존성','클라우드','전이 학습',
   '기계 독해','기계독해','MRC','Cloze','빈칸 채우기','객관식','추출형','추상형','SQuAD','KorQuAD','answer_start','BiDAF','DrQA','BERT',
   '시작 위치','끝 위치','stride','EM','Exact Match','정규화','pipeline','distilbert','오픈 도메인','RAG','환각','multi-hop',
 ],
 'nlp-w09': [
   '질의응답','정보 검색','정답 유형','질문 유형','질의 재생성','의문사','오류 전파','불리언','TF-IDF','BM25','코사인','어휘 불일치',
   '정답 후보','순위화','개체명','지식베이스','SPARQL','기계독해','MRC','Retriever','Reader','DPR','밀집 검색','RAG','환각','F1','Factoid',
   '추출형','생성형','기계번역','어순','어휘 중의성','형태론','대응 단위','규칙 기반','Vauquois','중간 언어','직접 방식','전이 방식',
   '통계 기반','병렬 코퍼스','조건부 확률','데이터 희소성','잡음 통로','베이즈','번역 모델','언어 모델','단어 정렬','EM 알고리즘','IBM Model',
   '구 번역 표','구 기반','디코딩','빔 탐색','BLEU','clipping','길이 벌점','BP','n-gram','정밀도','chrF','COMET','BERTScore',
   'seq2seq','인코더','디코더','문맥 벡터','정보 병목','어텐션','Transformer','위치 인코딩','셀프 어텐션','역번역','서브워드','BPE','OOV',
   '대화 시스템','사용자 주도','시스템 주도','ASR','NLU','DM','NLG','TTS','의도','슬롯','슬롯 채우기','BIO','joint learning',
   '대화 관리','FSA','Frame','우선순위','강화학습','POMDP','보상','정책','DST','Slot Error Rate','End-to-end','기능대화','일상대화','perplexity','tool calling',
 ],
 'nlp-w07': [
   '개체명','개체명 인식','NER','태그셋','주석 지침','질의응답','정보 검색','상호참조',
   'PER','LOC','ORG','MISC','OntoNotes','NORP','GPE','CoNLL',
   '규칙 기반','사전','gazetteer','지식 기반','온톨로지','부트스트랩','시드','지도학습','순차 레이블링','HMM','MEMM','CRF','BiLSTM','BERT',
   '정밀도','재현율','F1','조화 평균','정확도','strict','relaxed','부분 일치','micro','macro',
   'BIO','IOB1','IOB2','BIOES','BILOU','2N+1','불법 태그열',
   'MUC-6','KLUE','비식별화','GENIA','교착어','조사','형태소 단위','음절 단위','동형이의어',
   '언어 모델','통계적 언어 모델','확률 할당','다음 단어','연쇄 법칙','조건부 확률','결합 확률','최대 우도','MLE','코퍼스','자동완성',
   'N-gram','유니그램','바이그램','트라이그램','마르코프 가정','장기 의존성','L - N + 1','V^N','<s>','</s>',
   '로그 확률','언더플로','희소성','미등록어','OOV','미관측','스무딩','라플라스','add-k','add-1','Kneser-Ney','continuation',
   '보간법','보간','백오프','Katz','Stupid Backoff','할인','held-out',
   '퍼플렉서티','PPL','분기 계수','외부 평가','내부 평가','<unk>','임베딩','RNN','LSTM','Transformer',
   '정보 추출','비정형','관계형 튜플','튜플','지식 그래프','개체 연결','관계 추출','사건 추출','파이프라인','오류 전파','종단 간',
   'TACRED','ACE','no_relation','다중 클래스','불균형','Hearst','is-a','상하위','규칙 획득','속성-값',
   '의존 구문','준지도','의미 표류','원격 지도','Freebase','DBpedia','잡음 레이블','Open IE','술어','SemEval','KLUE-RE',
 ],
 'ml-w07': [
   '모델 기반 학습','사례 기반 학습','인스턴스','파라미터','최적화','함수','훈련 데이터','테스트 데이터','선형회귀','로지스틱','퍼셉트론','다층 퍼셉트론',
   'k 최근접 이웃','kNN','k-NN','최근접','이웃','다수결','라벨','K는','k=1','k=3','저체중','정상','비만',
   '거리측도','거리 측도','유클리디안','유클리드','맨하탄','맨해튼','직선거리','제곱근','절댓값','특징벡터',
   '관측치','새로운 관측치','Step1','Step2','Step3','분류','유전자','확진','코로나',
   '회귀','연속형','평균','가중치','기말고사','초매개변수','하이퍼파라미터','과대적합','과소적합','k 선택','오분류',
   'XAI','설명 가능성','신뢰성','공평성','공정성','책임성','투명성','바이어스','편향','의사결정 트리','의사결정트리','로지스틱 회귀',
   'XGBoost','앙상블','부스팅','배깅','MLP','딥러닝','블랙박스','트레이드오프','Trade Off','자율 주행','레벨','여신 심사','가심사','본심사',
   '설득','설득력','mRNA','백신','선형회귀','실적','사분면','사고 심각도','자동화',
 ],
 'ml-w06': [
   '퍼셉트론','특징 벡터','가중합','활성화 함수','바이어스','계단 함수','논리 게이트','AND','OR','NAND','XOR','선형 분리','결정 경계',
   '다층 퍼셉트론','MLP','은닉층','입력층','출력층','노드','완전 연결','순전파','비선형','가중치 행렬','행렬 곱',
   'MNIST','Fashion-MNIST','그레이스케일','픽셀','원-핫','클래스','ReLU','Softmax','Sigmoid','확률',
   '학습 데이터','정답','Ground Truth','레이블','예측값','손실 함수','MSE','평균제곱오차','BCE','CCE','교차 엔트로피','회귀','이진 분류','다중 분류',
   '역전파','경사하강법','학습률','연쇄법칙','Local Gradient','편미분','기울기','가중치 갱신','argmin',
   '학습 절차','에폭','허용범위','성능 평가','R2','SSR','SST','혼동 행렬','Confusion Matrix','TP','FP','FN','TN',
 ],
 'ml-w04': [
   '분류','클래스','레이블','카테고리','스팸','특징 벡터','특징 공간','홍길동','성춘향','학과','평점',
   '정수론','구분선','사후 확률','베이즈','분류 규칙','체조',
   '선형 판별','판별 함수','초평면','평면','선형 구분','linearly separable',
   '로지스틱 함수','시그모이드','미분','활성화 함수','오드','로그 오드','주사위',
   '베르누이','우도','Likelihood','log likelihood','크로스 엔트로피','cross-entropy',
   '경사하강법','편미분','학습률','argmin','바이어스','초기화',
 ],
 'nlp-w01': [
   'NLU','NLG','인공어','텍스트 분석','학제간','규칙 기반','통계 기반','신경망','사전학습',
   'ELIZA','튜링','Transformer','n-gram','word2vec','BERT','GPT','어텐션',
   '중의성','구조적 중의성','규칙의 예외','유연성과 확장성','교착어','형태소',
   '기계 번역','질의응답','기계 독해','텍스트 분류','감성 분석','문서 요약','추출 요약','생성 요약',
   '코퍼스','단어 임베딩','파이프라인','파싱','편향','환각','few-shot','벡터',
 ],
 'nlp-w02': [
   '표본공간','확률변수','확률질량함수','확률밀도함수','이산','연속',
   '결합확률','주변확률','조건부확률','연쇄법칙','마르코프 가정','bigram','trigram',
   '베이즈 정리','사전확률','사후확률','나이브 베이즈','기댓값','분산',
   '이항분포','다항분포','정규분포','Zipf','희소성',
   'MLE','MAP','우도','로그우도','스무딩','라플라스','Kneser-Ney','Good-Turing','가중치 감쇠',
   '정보량','엔트로피','조건부 엔트로피','결합 엔트로피','상호정보량','PMI',
   '교차 엔트로피','KL','Perplexity','Shannon',
   '원-핫','분산 표현','임베딩','노름','내적','코사인 유사도','TF-IDF','SVD','잠재 의미 분석','소프트맥스','선형변환',
   '음절','형태소','어절','실질 형태소','형식 형태소','자립 형태소','의존 형태소','이형태','교착어',
   '품사','체언','수식언','관계언','독립언','용언','관형사','부사','조사','어간','어미','선어말 어미',
   '품사 태깅','세종 태그셋','미등록어','서브워드',
   '구구조','문맥자유문법','생성 문법','구조적 중의성','의존구조','지배소','의존소','그래프 기반','전이 기반',
   '의미론','의미역','WSD','분포 가설','화용론','어휘 중의성',
 ],
 'nlp-w03': [
   '전처리','파이프라인','원시 텍스트','정제','수치 벡터','어휘 사전','피처 추출',
   '토큰화','토큰','타입','유니그램','바이그램','트라이그램','n-그램','희소성','스무딩',
   'word_tokenize','WordPunct','RegexpTokenizer','TweetTokenizer','sent_tokenize','punkt','약어',
   'OOV','[UNK]','서브워드','BPE','WordPiece','SentencePiece','병합','어휘 크기',
   '어절','형태소','교착어','KoNLPy','Okt','Kiwi','Mecab','Komoran','띄어쓰기','중의성',
   '품사 태깅','POS','Penn Treebank','태그셋','NNP','VBG','pos_tag','퍼셉트론','HMM','CRF','세종','조사','어미','선어말',
   '불용어','stopwords','감성 분석','not','도메인','기능어',
   '정규화','대소문자','case folding','유니코드','NFC','NFD','정규표현식','re.sub','HTML 태그','URL','이모지','replace',
   '철자 수정','autocorrect','편집거리','SymSpell','고유명사',
   '어간 추출','stemming','Porter','Lancaster','Snowball','접미사','battl','over-stemming',
   '표제어 추출','lemmatization','WordNet','표제어','lemmatize',
   '개체명','NER','BIO','B-LOC','PERSON','ORG','GPE','spaCy','ne_chunk','비식별화',
   'WSD','Lesk','gloss','문맥','중의성 해결',
   '문장 경계','SBD','종결어미',
   '순서','설계','통합 파이프라인','preprocess',
   '사전학습','BERT','GPT','문맥 임베딩','TF-IDF','BoW',
   '데이터 수집','데이터 전처리','모델 개발','모델 평가','모델 배포','Garbage In','정확도','정밀도','재현율','F1','drift','크롤링','Word2Vec','GloVe',
 ],
}

def build(key, quiz_path, out_path, meta):
    qs = extract(quiz_path)
    # 개념어 → 해당 개념을 다루는 문항 id 목록
    term_map = {}
    for t in TERMS[key]:
        ids = [q['id'] for q in qs
               if t.lower() in (q['q'] + ' ' + ' '.join(q['opts']) + ' ' + q['exp']).lower()]
        if len(ids) >= 2:                      # 2문항 이상 다뤄진 개념만 하이라이트
            term_map[t] = ids
    # 짧은 개념어가 긴 개념어에 포함되면 긴 쪽을 우선(하이라이트 중복 방지)
    terms_sorted = sorted(term_map, key=len, reverse=True)
    sec_count = collections.Counter(q['sec'] for q in qs)

    payload = {
        'meta': meta,
        'secCount': dict(sorted(sec_count.items())),
        'terms': [{'t': t, 'ids': term_map[t]} for t in terms_sorted],
        'items': qs,
    }
    js = ('/* 자동 생성 파일 — %s 에서 추출. 직접 수정하지 마세요. */\n'
          'window.QUIZ_DATA = %s;\n') % (quiz_path.split('/')[-1],
                                         json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
    io.open(out_path, 'w', encoding='utf-8').write(js)
    print('%-14s 문항 %d · 개념 %d · 절 %s' % (key, len(qs), len(term_map), dict(sec_count)))
    print('   ', ', '.join('%s(%d)' % (t, len(term_map[t])) for t in sorted(term_map, key=lambda x: -len(term_map[x]))[:14]))

build('nlp-w01', 'materials/자연어처리/week01-quiz100.html', 'courses/quiz/nlp-w01.js',
      {'title': '1주차 · 자연어처리 개요', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week01-quiz100.html'})
build('nlp-w02', 'materials/자연어처리/week02-quiz100.html', 'courses/quiz/nlp-w02.js',
      {'title': '2주차 · 수학과 언어학의 기본 원리', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week02-quiz100.html'})
build('nlp-w03', 'materials/자연어처리/week03-quiz100.html', 'courses/quiz/nlp-w03.js',
      {'title': '3주차 · 토큰화, 품사 태깅, 불용어 제거, 텍스트 정규화', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week03-quiz100.html'})
build('nlp-w04', 'materials/자연어처리/week04-quiz100.html', 'courses/quiz/nlp-w04.js',
      {'title': '4주차 · 텍스트의 전처리, 어휘, 구문 그리고 의미 분석', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week04-quiz100.html'})
build('ml-w06', 'materials/기계학습특론/week06-quiz100.html', 'courses/quiz/ml-w06.js',
      {'title': '6주차 · 다층 퍼셉트론', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week06-quiz100.html'})
build('nlp-w06', 'materials/자연어처리/week06-quiz100.html', 'courses/quiz/nlp-w06.js',
      {'title': '6주차 · 텍스트 요약, 텍스트 생성, 그리고 벡터 표현', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week06-quiz100.html'})
build('ml-w05', 'materials/기계학습특론/week05-quiz100.html', 'courses/quiz/ml-w05.js',
      {'title': '5주차 · 퍼셉트론', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week05-quiz100.html'})
build('nlp-w05', 'materials/자연어처리/week05-quiz100.html', 'courses/quiz/nlp-w05.js',
      {'title': '5주차 · 단어 표현, 텍스트 분류, 그리고 텍스트 유사도', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week05-quiz100.html'})
build('ml-w01', 'materials/기계학습특론/week01-quiz100.html', 'courses/quiz/ml-w01.js',
      {'title': '1주차 · 강의소개와 생성형 AI(이미지)', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week01-quiz100.html'})
build('ml-w02', 'materials/기계학습특론/week02-quiz100.html', 'courses/quiz/ml-w02.js',
      {'title': '2주차 · 인공지능 기초 수학', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week02-quiz100.html'})
build('ml-w03', 'materials/기계학습특론/week03-quiz100.html', 'courses/quiz/ml-w03.js',
      {'title': '3주차 · 선형 회귀', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week03-quiz100.html'})
build('ml-w04', 'materials/기계학습특론/week04-quiz100.html', 'courses/quiz/ml-w04.js',
      {'title': '4주차 · 로지스틱 회귀', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week04-quiz100.html'})
build('nlp-w07', 'materials/자연어처리/week07-quiz100.html', 'courses/quiz/nlp-w07.js',
      {'title': '7주차 · 개체명 인식, 언어 모델, 그리고 정보 추출', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week07-quiz100.html'})
build('ml-w07', 'materials/기계학습특론/week07-quiz100.html', 'courses/quiz/ml-w07.js',
      {'title': '7주차 · k 최근접 이웃과 XAI', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week07-quiz100.html'})
build('ml-w09', 'materials/기계학습특론/week09-quiz100.html', 'courses/quiz/ml-w09.js',
      {'title': '9주차 · 군집화 · 의사결정트리 · 딥러닝 소개', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week09-quiz100.html'})
build('nlp-w09', 'materials/자연어처리/week09-quiz100.html', 'courses/quiz/nlp-w09.js',
      {'title': '9주차 · 질의응답, 기계번역, 그리고 대화 시스템', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week09-quiz100.html'})
build('nlp-w10', 'materials/자연어처리/week10-quiz100.html', 'courses/quiz/nlp-w10.js',
      {'title': '10주차 · 토픽 모델링, 감성 분석, 그리고 기계 이해', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week10-quiz100.html'})
build('ml-w10', 'materials/기계학습특론/week10-quiz100.html', 'courses/quiz/ml-w10.js',
      {'title': '10주차 · 합성곱 신경망(CNN)', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week10-quiz100.html'})
build('ml-w11', 'materials/기계학습특론/week11-quiz100.html', 'courses/quiz/ml-w11.js',
      {'title': '11주차 · 딥러닝 이미지 분류', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week11-quiz100.html'})
build('nlp-w11', 'materials/자연어처리/week11-quiz100.html', 'courses/quiz/nlp-w11.js',
      {'title': '11주차 · 자연어처리 딥러닝 Ⅰ', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week11-quiz100.html'})
build('nlp-w12', 'materials/자연어처리/week12-quiz100.html', 'courses/quiz/nlp-w12.js',
      {'title': '12주차 · 자연어처리 딥러닝 Ⅱ', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week12-quiz100.html'})
build('ml-w12', 'materials/기계학습특론/week12-quiz100.html', 'courses/quiz/ml-w12.js',
      {'title': '12주차 · 딥러닝 영상 분할', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week12-quiz100.html'})
build('ml-w13', 'materials/기계학습특론/week13-quiz100.html', 'courses/quiz/ml-w13.js',
      {'title': '13주차 · 딥러닝 생성모델', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week13-quiz100.html'})
build('nlp-w13', 'materials/자연어처리/week13-quiz100.html', 'courses/quiz/nlp-w13.js',
      {'title': '13주차 · 형태소 · 품사 태깅 · 의미 · 개체명', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week13-quiz100.html'})
build('nlp-w14', 'materials/자연어처리/week14-quiz100.html', 'courses/quiz/nlp-w14.js',
      {'title': '14주차 · 질의 응답 · 기계 번역 · 문장 생성', 'quiz': '../materials/%EC%9E%90%EC%97%B0%EC%96%B4%EC%B2%98%EB%A6%AC/week14-quiz100.html'})
build('ml-w14', 'materials/기계학습특론/week14-quiz100.html', 'courses/quiz/ml-w14.js',
      {'title': '14주차 · 객체 검출 · 생성형 텍스트', 'quiz': '../materials/%EA%B8%B0%EA%B3%84%ED%95%99%EC%8A%B5%ED%8A%B9%EB%A1%A0/week14-quiz100.html'})
