DL.c :
simply just take DL_result.txt and ComponentInfo.txt as input and generate DeepLearning.txt as output : good looking output file with NodeNo, LineNo and SuspiciousnessScore.

sliceDL.c : 
Never executed, but is meant to take input from sliceResult.txt and take input - componentInfo.txt, DL_result.txt and generate SliceDeepLearning.txt (which is empty now) because it was never executed because there was no sliceResult.txt file. 

// ---------------------------------------------------------------------------------------------------

DeepLearning.txt and SliceDeepLearning.txt :
Rank : LineNo : SuspiciousnessScore

translate.c : 
Simply find 368 (line of error) in the output of both DL.c and sliceDL.c and print the rank in DLFinalresult.txt. 

//---------------------------------------------------------------------------------------------------

ComponentInfo.txt : 
No of nodes : 57
Line numbers list

covMatrix.txt :
Coverage matrix of the 57 nodes for all the test cases. (already sliced, so only 57 nodes, not all the nodes in the code)

DL_result.txt :
Simply the list of suspiciousness scores of all the nodes in the same order as the line numbers list in ComponentInfo.txt

error.txt :
The error vector of all the test cases. 1 for failed and 0 for passed test cases.


//---------------------------------------------------------------------------------------------------
CAN.log: 
Simple logs

CAN.py : 
Main file

dev.cfg : 
Configuration file for CAN.py

DLFinalresult.txt :
Ranks of the line number 368 in both DL and sliceDL results. 

DeepLearning.txt : 
NodeNo : LineNo : SuspiciousnessScore

FL_result.txt :
Simply cp DeepLearning.txt to FL_result.txt, nothing else.

installDL.sh : 
The shell script

k_readme.md :
This file!

logging.conf :
Configuration file for logging in CAN.py

Readme.txt :
The readme by authors.

requirements.txt :
The requirements.

StdXMLParser.java :
The code in which we have to find bug.
//---------------------------------------------------------------------------------------------------









- According to me there is no mention of two slicing in the paper and it is not getting used in this code also
- Maybe we can improve in these areas - Initial slicing and final slicing. Can use some tools, call stacks or something to improve the slicing and then use the same DL technique to get better results.



