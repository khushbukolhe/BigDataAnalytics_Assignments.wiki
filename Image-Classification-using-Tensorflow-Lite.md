# BIG DATA ANALYTICS AND APPLICATIONS

## LAB ASSIGNMENT #5

## Team Members

Khushbu Kolhe - 9

Shreya Shridhar -21


## Objective 

Create the Following Android Applications:

1. Image classification (fuzzy) and object detection through the Spark API(the same as Lab 3 assignment)

2. TensorFlow Server REST API & Web Client

3. Image Classification using Tensorflow Lite


## Features 
 
### Tensorflow

TensorFlow is an open source software library for numerical computation using data flow graphs. Nodes in the graph represent mathematical operations, while the graph edges represent the multidimensional data arrays (tensors) communicated between them. The flexible architecture allows you to deploy computation to one or more CPUs or GPUs in a desktop, server, or mobile device with a single API. TensorFlow was originally developed by researchers and engineers working on the Google Brain Team within Google's Machine Intelligence research organization for the purposes of conducting machine learning and deep neural networks research, but the system is general enough to be applicable in a wide variety of other domains as well.

## Steps Involved

In this assignment, we have considered 5 image categories of our project dataset - **donut , dumplings, sushi, french fries and hotdogs.** 

### Task 1 :  Image Classification using Tensorflow Lite

For thiis task we have consider various labels to keep the app generic 

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/labels.png">

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.49.06%20PM.png">

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.49.19%20PM.png">

Accuracy of our model is **40.4%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.48.28%20PM.png">

Then to see how the model is we have launched tensorboard. For this we ran the following command inside data folder

**tensorboard --logdir=logs**

Then open the link generated to view the tensorboard.

**Cross-Entropy**

The cross entropy has decreased very slowly from approx. 5.00 in first epoch to approx. 0.30 in the 500th epoch.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.51.05%20PM.png">

**Graph**

The graph visualization helps to understand the complicated tensorflow computation.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.51.25%20PM.png">

**Distributions**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.51.40%20PM.png">

**Histogram**

The histogram shows how the distribution of tensors like weight, bias, cross_entropy has changed over time.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/CNN/Screen%20Shot%202018-04-05%20at%202.51.49%20PM.png">



### Task 2 : Inception Model for our project dataset

For this task, we first run the **retrain.py** to retrain the last layer of our inception model.

**Code snippet**

We are using the validation size as 100 to retrain the last layer.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/validation%20batch%20size.JPG">


Output_labels.txt and Output_graph.pb along with retrain_logs from train and validation are generated.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/retrainOutput.png">

Accuracy of our Inception model is **97.2%** .

Then we use the following test image is used to test our model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/testimage.jpg">

Accuracy Score is generated for our test image when we ran **label_image.py** 

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/Screen%20Shot%202018-04-05%20at%201.32.10%20PM.png">

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/test%20image%20accuracy.JPG">

Our model has predicted the image very well with an accuracy of **96.05%** as donut.

Then to see how the model is we have launched tensorboard. For this we ran the following command inside data folder

**tensorboard --logdir=train**

Then open the link generated to view the tensorboard.

**Graph**

The graph visualization helps to understand the complicated tensorflow computation.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/Screen%20Shot%202018-04-05%20at%201.50.15%20PM.png">


### Train Logs

**Accuracy and Cross-entropy**

Accuracy of our train data increases and cross entropy decreases as it reaches 100th step.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/train/Screen%20Shot%202018-04-05%20at%201.51.40%20PM.png">

**Final Training Ops**

Train logs are generated for biases and weights summaries which shows max, min, mean and standard deviation change over time.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/train/Screen%20Shot%202018-04-05%20at%201.51.53%20PM.png">

**Histogram**

The histogram shows how the distribution of tensors like weight, bias and Wx+b has changed over time.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/train/Screen%20Shot%202018-04-05%20at%201.53.08%20PM.png">

### Validation Logs

**Accuracy and Cross-entropy**

Accuracy of our test data increases and cross entropy decreases as it reaches 100th step.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/validaion/Screen%20Shot%202018-04-05%20at%201.53.47%20PM.png">

**Final Training Ops**

Train logs are generated for biases and weights summaries which shows max, min, mean and standard deviation change over time.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/validaion/Screen%20Shot%202018-04-05%20at%201.53.36%20PM.png">


**Histogram**

The histogram shows how the distribution of tensors like weight, bias and Wx+b has changed over time.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Inception/validaion/Screen%20Shot%202018-04-05%20at%201.53.21%20PM.png">




### Task 3 : Flask Web Application for our project dataset

For this task, we first need to use the output labels and graph generated from the Inception model when **retrain.py** 

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/Retrain%20of%20CNN.png">

We are using the following code to launch the application using Flask.
 
<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/code1.JPG">

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/code2.JPG">

The **Output_labels.txt** and **Output_graph.pb** are saved into data folder. This is the input for our application.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/data%20used.JPG">

**Output_labels.txt** contains the following which is used for prediction.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/output_labels.JPG">

To run the Flask application we need to install few plugins - **Flask , Flask_Cors , gunicorn** 

Then to run we use the following commands

**set FLASK_APP=label_image.py**

**flask run**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/flask%20run%20command.png">

Now open the link in a browser.It opens in the **index.html**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/launch%20web%20page.png">

### Predictions for 5 different food images

**Prediction of Hotdogs**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/hotdogs%20prediction.png">


Accuracy of Hotdogs is **88.3%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/hotdogs.JPG">

**Prediction for donut**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/donut%20prediction.png">

Accuracy of donut is **74.9%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/donuts.JPG">

**Prediction for Dumplings**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/dumplins%20prediction.png">

Accuracy of dumplings is **79.6%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/dumplins.JPG">

**Prediction for french fries**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/french%20fries.png">

Accuracy of french fries is **84.4%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/frenchfries.JPG">

**Prediction for sushi**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/sushi%20prediction.png">

Accuracy of sushi is **90.3%**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/sushi.JPG">





## Compare Accuracy of CNN and Inception Model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/accuracy%20compare.JPG">

On comparing the accuracy of our CNN model and Inception models, we find that our model has better accuracy for inception with **97.2%**

## Accuracy of different objects predicted using Flask.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB5/Documentation/Flask/accuracy%20flask.JPG">

Looking at the predictions, we find that our model has predicted Sushi with an accuracy of **90.3%** .



## Configuration 

* PyCharm  

* Tensorflow using Anaconda 3

* Python 3.6



## Source Code

### CNN Model

https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/tree/master/LAB5/Source%20Code/CNN/MNIST_CNN

### Inception Model

https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/tree/master/LAB5/Source%20Code/Inception

### Flask Web Application

https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/tree/master/LAB5/Source%20Code/flask

## Contribution 


Shreyaa Sridhar (21) - 50 %

Khushbu Kolhe (9) - 50%


## References 

https://github.com/gskielian/JPG-PNG-to-MNIST-NN-Format

https://www.tensorflow.org/tutorials/image_recognition

https://www.tensorflow.org/tutorials/image_retraining

https://becominghuman.ai/transfer-learning-retraining-inception-v3-for-custom-image-classification-2820f653c557


