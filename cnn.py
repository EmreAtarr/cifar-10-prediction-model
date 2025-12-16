# %% veri seti içeriye aktarma preporcecing: normalizasyon
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar10 # veri seti
from tensorflow.keras.utils import to_categorical # endcoding
from tensorflow.keras.models import Sequential # siralı model
from tensorflow.keras.layers import Conv2D,MaxPooling2D # feature extraction
from tensorflow.keras.layers import Flatten,Dense,Dropout # classification
from tensorflow.keras.optimizers import RMSprop 
from tensorflow.keras.preprocessing.image import ImageDataGenerator # data augmentation

from sklearn.metrics import classification_report

import warnings
warnings.filterwarnings("ignore")

# load cifar10
(x_train,y_train),(x_test,y_test) = cifar10.load_data()

# görselleştirme
class_labels = ["Airplane","Automobile","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"]

# bazi görüntüleri ve etiketleri görselletştirme
fig , axes = plt.subplots(1, 5,figsize = (15,10))

for i in range(5):
    axes[i].imshow(x_train[i])
    label = class_labels[int(y_train[i])]
    axes[i].set_title(label)
    axes[i].axis("off")
plt.show()

# veri seti normalizasyonu
x_train = x_train.astype("float32")/255
x_test = x_test.astype("float32")/255

#one-shot coding

y_test = to_categorical(y_test,10) # class car bu nedenle 10 yazıyoruz cifar 0 da 10 başlık var
y_train = to_categorical(y_train,10)
#%% veri arttirimi (data augementation)
datagen = ImageDataGenerator(
    rotation_range = 20, # 20 derece çevir
    height_shift_range = 0.2, # dikeyde %20 harekt
    width_shift_range = 0.2, # yatayda %20 hareket
    shear_range = 0.2, # gırüntü üzerinde kaydırma
    zoom_range = 0.2, # %20 yakınlaştırma
    horizontal_flip = True, # görüntüyü ters çevirme
    fill_mode = "nearest" # bbos alanları doldurmak için en takın picel değerlerini almak
    )

datagen.fit(x_train) # data augementation i eğitim verileri üzerinde uygula


#%% crate ,compile and train model
model = Sequential()
# feature extraction : CONV => RELU => CONV => RELU => POOL => DROPOUT
model.add(Conv2D(32, (3,3),padding = "same", activation = "relu", input_shape = x_train.shape[1:]))
model.add(Conv2D(32, (3,3), activation = "relu"))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25)) # bağlantılar %25 ini rasgele olaarak kapatır

# 2.feature extraction :
model.add(Conv2D(64 , (3,3),padding = "same" , activation = "relu"))
model.add(Conv2D(64 , (3,3), activation = "relu" ))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25))

# 2.feature extraction :
model.add(Conv2D(128 , (3,3),padding = "same" , activation = "relu"))
model.add(Conv2D(128 , (3,3), activation = "relu" ))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25))

# classification : flatten ,dense ,relu,dropaut,dense(output layer)

model.add(Flatten())
model.add(Dense(512,activation = "relu"))
model.add(Dropout(0.5))
model.add(Dense(10,activation = "softmax"))

model.summary()
                 
model.compile(optimizer = RMSprop(learning_rate = 0.0001 , decay = 1e-6),
              loss = "categorical_crossentropy",
              metrics = ["accuracy"])

history = model.fit(datagen.flow(x_train,y_train,batch_size = 256),
          epochs=50,
          validation_data = (x_test,y_test)
          )

#%%
# Modeli kaydet
model.save("cnn_cifar10_model.h5")
print("Model kaydedildi!")

              

#%%  test model and evaluate performance
y_pred = model.predict(x_test) # y_pred = [0,1] mesela 0.8 cıkarsa %80 olma olasılığı olarak tarif edilir
y_pred_class = np.argmax(y_pred,axis=1) # tahmin edilen sınıfları al
y_true = np.argmax(y_test,axis= 1)
y_true = np.argmax(y_test,axis=1)

# classifaction report hesapla
report = classification_report(y_true, y_pred_class,target_names=class_labels)
print(report)

plt.figure()
# kayıp grafikleri
plt.subplot(1,2,1) # 1 satir 2 sütün ve 1.subplot
plt.plot(history.history["loss"],label = "Train Loss")
# Hata Düzeltildi: val_Loss -> val_loss
plt.plot(history.history["val_loss"],label = "validation Loss") 
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()

# accuracy
# Hata Düzeltildi: konum 3 -> 2
plt.subplot(1,2,2) 
plt.plot(history.history["accuracy"], label = "Train Accuracy")
plt.plot(history.history["val_accuracy"], label = "validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Traning and Validation Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()