environment creation :- 
environment.yml is provided 
command :- conda env create -f environment.yml -n new_env_name


GAN MODEL RUNNING :-



CNN MODEL and Resnet Model Training :- 

CNN Model :-
Relu Activation Functions 
Batch Normalization layers (Allows for higher learning rates.)
Dropout(p=0.4) layers (prevents overfitting)
Regularization includes  L2 weight decay(keeps weights small). Loss_total =Loss_original +λ∑W2

Resnet Model :-
Uses residual blocks with skip connections to allow training of deep networks.
Each block learns a residual function F(x) instead of a full transformation.
Optimizer: Adam with a learning rate of 1e-4.
Loss Function: CrossEntropyLoss – suitable for multi-class classification.
Mini-batch size: 32.

Input Data according to our code -> 

1. Folder containing images named as Croppedmicrograph1 .
 Give folder path in start of main section eg.:- C:\Users\ANVESH\OneDrive\Desktop\lbp\Microstructure-GAN\app\with_microconstituent\input\highcarbon-micrographs\For Training\Cropped

2. micrograph dataset excel file :- containing 2 columns image name column as micrograph1 and so on  , and primary_microconstituent column
   give excel file path in start of main section eg.:-
   "C:\Users\ANVESH\OneDrive\Desktop\lbp\new_metadata.xlsx"

run :-
Python cnn_model.py -> it will save microstructure_model.pth (weights) in same folder
Python resnet_classify.py -> it will save resnet18_microstructure.pth (weights) in same folder 



WEB_APP:-

Keep cnn_model.py and resnet_classify.py in same file as this to import

Give path of saved checkpoints at required regions:-
# Update these paths if your files are located elsewhere
GAN_CHECKPOINT_WITH_CONSTITUENT = 'last-v1.ckpt'
GAN_CHECKPOINT_WITHOUT_CONSTITUENT = 'last.pth'
CNN_CHECKPOINT = 'microstructure_model.pth'
RESNET_CHECKPOINT = 'resnet18_microstructure.pth'

run:- streamlit run app_new.py


