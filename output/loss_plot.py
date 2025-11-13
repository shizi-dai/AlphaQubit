import matplotlib.pyplot as plt
import pickle

def loaderLoss(file_name):
    with open(file_name, 'rb') as f:
        loss = pickle.load(f)
    return loss
def plotLoss(loss,lossName):
    plt.figure()
    plt.plot(loss)
    plt.xlabel('Epoch')
    plt.ylabel('Average Training Loss')
    plt.title(lossName)
    plt.savefig('img/'+lossName+'.png')
    # plt.show()

plotLoss(loaderLoss('loss_epoch_train_list.pkl'),'loss_epoch_train_list')
plotLoss(loaderLoss('loss_epoch_val_list.pkl'),'loss_epoch_val_list')
plotLoss(loaderLoss('loss_eachFile_train_list.pkl'),'loss_eachFile_train_list')
plotLoss(loaderLoss('loss_eachFile_val_list.pkl'), 'loss_eachFile_val_list')
plotLoss(loaderLoss('loss_eachFile_test_list.pkl'),'loss_eachFile_test_list')

