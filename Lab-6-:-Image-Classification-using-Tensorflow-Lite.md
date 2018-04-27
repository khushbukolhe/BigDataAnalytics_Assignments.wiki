# BIG DATA ANALYTICS AND APPLICATIONS

## LAB ASSIGNMENT #6

## Team Members

Khushbu Kolhe - 9

Shreyaa Sridhar -21


## Objective 

Create the Following Android Applications:

1. TensorFlow Server REST API & Web Client

2. Image Classification using Tensorflow Lite


## Features 
 
### Tensorflow

TensorFlow is an open source software library for numerical computation using data flow graphs. Nodes in the graph represent mathematical operations, while the graph edges represent the multidimensional data arrays (tensors) communicated between them. The flexible architecture allows you to deploy computation to one or more CPUs or GPUs in a desktop, server, or mobile device with a single API. TensorFlow was originally developed by researchers and engineers working on the Google Brain Team within Google's Machine Intelligence research organization for the purposes of conducting machine learning and deep neural networks research, but the system is general enough to be applicable in a wide variety of other domains as well.

## TensorFlow Lite

TensorFlow Lite is TensorFlow's lightweight solution for mobile and embedded devices.It enables low-latency inference of on-device machine learning models with a small binary size and fast performance supporting hardware acceleration.TensorFlow Lite uses many techniques for achieving low latency like optimizing the kernels for specific mobile apps, pre-fused activations, quantized kernels that allow smaller and faster (fixed-point math) models, and in the future, leverage specialized machine learning hardware to get the best possible performance for a particular model on a particular device.

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/lite.JPG">


## Steps Involved

### Task 1: TensorFlow Server REST API & Web Client

For this task we connect our Tensorflow application with android using Flask.

Code Snippet for label_image.py

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/label_imagecode1.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/label_imagecode2.JPG">


Create a simple android application, to connect to the tensorflow server and make prediction. Code used for application to connect to my system using ip address

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/ip%20connect.JPG">


Output generated 

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/UI.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/prdiction.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/Flask/predict1.JPG">

Accuracy for caesar salad is 40.3%.

### Task 2:  Image Classification using Tensorflow Lite

For this task we have considerd various labels to keep the app generic. Following is the image of labels.txt.

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/labels.png">

## Code Snippets

Image Classifier Code 
<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/imageclassifiercode.png">

Code to access camera.
<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/cameracode.png">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/camera2basiccode.png">

Auto fit code.
<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/autofitcode.png">

## Output 

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/IMG-6834.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/IMG-6840.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/IMG-6856.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/IMG-6861.JPG">

<img src="https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB6/Documentation/tensorflowlite/IMG-6862.JPG">

## Compare the results from the above three methods

Using Tensorflow
1) The image of water jug is predicted as 95% as water jug.
2) The image of laptop is predicted as 90% as laptop.
3) The image of remote control is predicted as 85% as remote control.
4) The image of computer keyboard is predicted as 39% as computer keyboard.
5) The image of wall clock is predicted as 90% as wall clock.

Using TensorFlow Server REST API & Web Client

Accuracy of Caesar salad is 40.3% and even when my dataset contains three types of salads , it predicts well.

## Configuration 

* PyCharm  

* Tensorflow 

* Python 3.6

## Source Code

### Tensorflow Lite

https://github.com/khushbukolhe/BigDataAnalytics_Assignments/tree/master/LAB6/Source%20Code/TensorflowLite-master

### Tensorflow REST API Flask

https://github.com/khushbukolhe/BigDataAnalytics_Assignments/tree/master/LAB6/Source%20Code/Tensorflowrestapi-flask

## Contribution 

Khushbu Kolhe (9) - 50%

Shreyaa Sridhar (21) - 50 %

## References 

https://github.com/lizhangqu/TensorflowLite

https://android.jlelse.eu/handmade-backend-for-android-app-using-python-flask-framework-b173ba2bb3aa

https://stackoverflow.com/questions/20257266/how-to-access-localhost-from-a-genymotion-android-emulator

https://github.com/Audhil/FlaskWithAndroid

