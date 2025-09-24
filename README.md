<a name="readme-top"></a>

# 



Now viewing Attempt 1
Skip To Content
Dashboard

    Kevin Bell
    Account

Dashboard
Courses
Calendar
Inbox
History
Kaltura
My Media

    Help


      


    CS 5580 ONL Fall 2025 24806Assignments

Fall 2025

    Home
    Announcements
    Modules
    Assignments
    Discussions
    Quizzes
    Grades
    7
    Syllabus
    Pages
    Files
    People
    Chat
    Starfish
    Student Resources
    Course Evaluations
    Zoom
    Lucid (Whiteboard)
    VitalSource Course Materials
    Simple Syllabus

🎯 Module 5 - Inferential Statistics and Visualization
🎯 Module 5 - Inferential Statistics and Visualization
Due: Sun Sep 28, 2025 11:59pmDue: Sun Sep 28, 2025 11:59pm
Ungraded, 100 Possible Points100 Points Possible
Attempt
In Progress
NEXT UP: Submit Assignment
Unlimited Attempts Allowed

The goal of this assignment is to get us closer to predictive analysis.

We need to be able to visualize and identify the most likely candidates in the data that will be of the most predictive power. In other words, which columns (or subset) of data will help us predict the answer?

So, what will help us predict who will survive and who will die?

 
Data for this assignment:

We will use the Titanic data set from encyclopedia-titanica.org.

The following file contains the entire Titanic Crew data set: Titanic Crew.csv

Download Titanic Crew.csv

We want to ask: What is/are the data with the most predictive power?

We are going to do EDA (Exploratory Data Analysis) to figure that out.
 
Cleaning and Filtering

There is a URL column. That is data about the people. You can use it to look into more detail about the people if you would like. However, for the analysis, drop the column.

Filter out all people that do not have a 'LOST' or 'SURVIVED' entry in the 'Survived?' column. There are various reasons why people did not have those entries. For example, they might have been crew, but were not on board the Titanic at the time it capsized.

 
Tasks
Chi-Squared tests:

    Perform a Chi-Squared test on the 'Gender' column using 'Survived' as the dependent variable. What did you find? What does it mean?
    Perform a similar Chi-Squared on 'Class/Dept' (which department the crew worked in) using 'Survived' as the dependent variable. What did you find? What does it mean?
    Perform a similar Chi-Squared on 'Joined' using 'Survived' as the dependent variable. What did you find? What does it mean?

 
ANOVA:

    Perform an ANOVA on 'Class/Dept' as it is given in the data set using 'Age' as the dependent variable.
        If there is statistical significance, do a Tukey HSD comparison and report which departments are statistically significant from each other.
        Regardless, report on what you found and what it means.

 
AGE Correlation:

We know from the textbook that age was one of the best predictors of survival for the passengers.

Was there a correlation between age and survival for the crew?

Do the following (use both Pearson's and Spearman's correlations):

    What is the correlation of 'age' to 'survived'?

 

You should have two results because you use Peason's and Spearman's correlations.

 
Bivariate Visualizations:

Do the following at least 3 times (AT LEAST 3 visualizations):

    Create a bivariate visualization (e.g. scatter plot) between the 'Survived' column and another.

    You may separate columns - like you did with the Gender column - and visualize subsets of the data if you think that will increase your understanding. For example, you can do a scatter plot of 'Survived' and female.

 
Multivariate Visualization:

Now we need to see the actual interaction between multiple variables.

Use AT LEAST one multivariate visualization (like Parallel Coordinates, heat map, or pair plot of multiple columns).
 
Report which features - Part 1:

At this point explain (hardcode your answer) as to which feature(s) you would use and why.

Here is a good example:

My top features:

    Occupation

    Cabin

My reasoning simple: These two are horrible at predicting! I really doubt that you would pick these. :)
When I did some visualization I found ....
And let me tell you about the results from Chi-squared...

When making part 1 please DO NOT take into account the activities that are after this part.

This part (part 2) may vary drastically from student to student.
Feature Selection

Do the following:

    Perform Recursive Feature Elimination (RFE) using logistic regression as the model to determine the top features. How many you want is up to you.
    Perform SelectKBest using chi-squared as the scorer to determine the top features. How many you want is up to you.

 
Report which features - Part 2:

At this point explain (hardcode your answer) to which feature(s) RFE and SelectKBest reported.

Here is a good example:

RFE reported these top X features:

    Feature 1

    Feature 2

    Ect.

SelectKBest reported these top X features:

    Feature 1

    Feature 2

    Ect.

This part will be very similar to other students.

Please DO NOT write about your previous results from part 1. That is not relevant now.

 
Report which features - Part 3:

Combine what you have learned from Parts 1 and 2.

Tell me what features you suggest and why.

This part will vary considerably from student to student.
Some Rubric (2)		
Some Rubric (2)
Criteria	Ratings	Pts
Perform a Chi-Squared test on the 'Sex' column using 'Survived' as the dependent variable. What did you find? What does it mean?
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Perform a similar Chi-Squared on 'Class/Dept' using 'Survived' as the dependent variable. What did you find? What does it mean?
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Perform a similar Chi-Squared on 'Embarked' using 'Survived' as the dependent variable. What did you find? What does it mean?
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Perform an ANOVA on 'Class/Dept' as it is given in the dataset using 'Age' as the dependent variable. If there is statistical significance, do a Tukey HSD comparison and report which Class/Dept are statistically significant from each other. Regardless, report on what you found and what it means.
	
10 pts
Full Marks
0 pts
No Marks
	
/ 10 pts
What is the correlation of 'age' to 'survived'? You should have two results: one for Pearson and one for Spearman.
	
8 pts
Two correlations (Pearson and Spearman)
4 pts
One correlation
0 pts
No Marks
	
/ 8 pts
Create three (3) bivariate visualizations (e.g. scatterplot) between the 'Survived' column and another.
	
25 pts
Full Marks
0 pts
No Marks
	
/ 25 pts
Use a mutlivariate visualization (like a Parallel Coordinates, heat map, pair plot of multiple columns, etc.)
	
13 pts
Full Marks
0 pts
No Marks
	
/ 13 pts
Part 1 - At this point explain (hardcode your answer) as to which feature(s) you would use and why.
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Part 2- At this point explain (hardcode your answer) as to which feature(s) your RFE and SelectKBest reported.
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Part 3 - Combine what you have learned from Parts 1 and 2. Tell me what features you suggest and why.
	
4 pts
Full Marks
0 pts
No Marks
	
/ 4 pts
Total Points: 0

Choose a submission type
Drag a file here, or click to select a file to uploadDrag a file here, orChoose a file to uploadFile permitted: PY
or
 


--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Souce Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bellKevin.me) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right"><a href="#readme-top">back to top</a></p>
