# AlphaQubit
We implement the quantum error-correction decoder of the article "Learning high-accuracy error decoding for  quantum processors".

# Start
1. Download data from the article and put it on the same-level directory of AlphaQubit, or you can change the data path in the file "modelTrain_BZ_d5.py".
2. Check the param "channels" and other param of the file in the directory "AlpfaQubit" "SyndromeTransformer" to adjust the model param. 
3. Run the file "modelTrain_BZ_d5.py" to train model.

# Notice
1. I've train and test it about 120 epochs, but the loss can't go down. Maybe the hyperparameter is wrong, or the data embedding style is wrong.
2. Because I just want to test it, I don't use all data in the article, but a part of it. Well, the other reason is that I have not sufficient gpu memory.
