# BIG DATA ANALYTICS AND APPLICATIONS

## LAB ASSIGNMENT #2

## Team Members

Khushbu Kolhe - 9 

Shreyaa Sridhar - 21

## Objective 

**1. Spark Programming** 

To write a spark program for the following Machine Learning Task. Use   the   project   dataset   for   Image   Classification/Object   Detection   Problem.   Handle   fuzzy classification/object  detection  task  using  at  least  two  classification  algorithms  (e.g.,  Decision  Tree, Random Forest, Naïve Bayes). 

Report the accuracy and confusion matrix obtained.

In the Wiki Page, include a brief description of your dataset and your approach and results for image classification.

**2. Android Application using Spark API/Clarifai API**

Write an Android application  

1.Image classification/object detection using Clarifai API https://www.clarifai.com/api

2.Image classification (fuzzy) and object detection through the Spark API

## Features 
 
### Clarifai API

The Clarifai API offers image and video recognition as a service.You send inputs (an image or video) to the service and it returns predictions.The type of prediction is based on what model you run the input through. For example, if you run your input through the 'food' model, the predictions it returns will contain concepts that the 'food' model knows about. If you run your input through the 'color' model, it will return predictions about the dominant colors in your image.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/ClarifaiAPI.png">

### OpenIMAJ
OpenIMAJ is a set of libraries and tools for multimedia content analysis and content generation. OpenIMAJ is very broad and contains everything from state-of-the-art computer vision and advanced data clustering, through to software that performs analysis on the content, layout and structure of webpages.

### Naive Bayes Model

Naive Bayes classifiers are a family of simple probabilistic classifiers based on applying Bayes theorem with strong independence assumptions between the features.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/naivebayes1.JPG">

Naive Bayes classification formula is 

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/naiveformula.JPG">


### Random Forest Model

Random forests or random decision forests are an ensemble learning method for classification, regression and other tasks, that operate by constructing a multitude of decision trees at training time and outputting the class that is the mode of the classes (classification) or mean prediction (regression) of the individual trees.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/rf1.JPG">

### Decision Tree Model

Decision tree learning uses a decision tree (as a predictive model) to go from observations about an item (represented in the branches) to conclusions about the item's target value (represented in the leaves). It is one of the predictive modelling approaches used in statistics, data mining and machine learning. Tree models where the target variable can take a discrete set of values are called classification trees; in these tree structures, leaves represent class labels and branches represent conjunctions of features that lead to those class labels. Decision trees where the target variable can take continuous values (typically real numbers) are called regression trees.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/decisiontree1.JPG">

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB2/Documentation/decisiontree2.JPG">

### Confusion Matrix

A confusion matrix is a table that is often used to describe the performance of a classification model (or "classifier") on a set of test data for which the true values are known. The confusion matrix itself is relatively simple to understand, but the related terminology can be confusing.

![image](https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_4/Documentation/Diagram.png )

True Positive (TP) - Action is positive and prediction is also positive

True Negative (TN) - Action is negative and prediction is also negative

False Positive (FP) - Action is negative but prediction is positive

False Negative (FN) - Action is positive but prediction is negative
 

### Accuracy 

Accuracy of a model is given by how often is the classifier correct. Formula Used to calculate the accuracy of a model is 

**Accuracy = (TP+TN)/total**


## Steps Involved

### 1. Image Classification / Object Detection using Spark Program

In this assignment, we have considered three class - **"Tacos, Chalopas, Waffle"** , related to our project ( which is about Food recognition ). 

First we ran the ObjectDetection.java code to detect the objects from the video and extract the features. 

Code ran successfully and output Features.txt was generated.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/ObjectDetection.java.png">

**Features.txt** 

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/featuresGenerated.png">

Then, to extract features we are using the keyframes generated from previous assignment. 

Code ran successfully and features for each type of food was generated ( Tacos.txt, Chalopas.txt, Waffle.txt )

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/ObjectFeatureExtraction.png">

Now for Image Classification, we have used the features.txt , tacos.txt, chalopas.txt and waffle.txt to classify image.

For testFeatures.txt , we have combined the values generated in Tacos.txt, Chalopas.txt and Waffle.txt.

**TestFeatures.txt**

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/TextFeaturesGenerated.png">

Train data is considered as Features.txt and test data as testFeatures.txt.

Fuzzy Logic used for classification and prediction for each of the model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB3/Documentation/Spark/Fuzzy%20logic.png">

Now the decision tree model is run and confusion matrix and accuracy was generated based on our model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/DesicionTreeConfusionMatrix.png">

Then the Random Forest Model is run and confusion matrix and accuracy was generated based on our model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-And-Applications_ICP/blob/master/ICE_6/Documentation/RandomForestConfusionMatrix.png">

Then the Naive Bayes Model is run and confusion matrix and accuracy was generated based on our model.

<img src="https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/blob/master/LAB3/Documentation/Spark/NaiveBayesConfusionMatrix.png">

### Summary

Based on our dataset, we have received an accuracy of 66% for Naive Bayes Model and 33% for Random Forest and Decision Tree Model. On comparing the accuracy of each model, Naive Bayes is the best suite for our dataset.


### Android Application for Image Classification / Object Detection using Clarifai API

Here I have developed an android application, which predicts the image using Clarifai API. 
![IMG1](https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB3/Source%20Code/ObjectDetectionAndClarificationUsingClarify/Documentation/PredictionFirstPage.png)

Select images from gallery

![IMG1](https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB3/Source%20Code/ObjectDetectionAndClarificationUsingClarify/Documentation/SelectedImage.png)

Image selected for prediction

![IMG1](https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB3/Source%20Code/ObjectDetectionAndClarificationUsingClarify/Documentation/PredictionFirstPage.png)

Predictions done using clarify

![IMG1](https://github.com/khushbukolhe/BigDataAnalytics_Assignments/blob/master/LAB3/Source%20Code/ObjectDetectionAndClarificationUsingClarify/Documentation/PredictedImage.png)


## Configuration 

* Intellij IDE 

* Apache Spark( we have used the spark 2.2.1 version )

* Android Studio

## Source Code

### Image Classification / Object Detection using Spark Program

https://github.com/shreyaabadri/Big-Data-Analytics-and-Applications-Lab-Assignments/tree/master/LAB3/Source%20Code/Spark


### Image Classification / Object Detection using Clarifai API - Android Application

https://github.com/khushbukolhe/BigDataAnalytics_Assignments/tree/master/LAB3/Source%20Code/ObjectDetectionAndClarificationUsingClarify/Source

### Image Classification / Object Detection using Spark API - Android Application


## Contribution 

Khushbu Kolhe (9) - 50%

Shreyaa Sridhar (21) - 50 %

## References 

https://www.clarifai.com/developer/

https://spark.apache.org/docs/1.5.1/mllib-naive-bayes.html

hhtps://spark.apache.org/docs/1.5.1/mllib-random-forest.html

https://spark.apache.org/docs/1.5.1/mllib-decision-tree.html

https://github.com/Clarifai/clarifai-android-starter

http://openimaj.org/
