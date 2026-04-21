# Copyright (c) XX).
# All rights reserved.
#
"""
Created on 2020-08-11

@author: XX

usage : 
    python CAN.py dev
"""
import dgl #for graph learning - GNN and message passing
import numpy as np #for matrices and coverage data
import sys #for command line parameters
from configparser import ConfigParser #used to read dev.cfg
import logging.config #for logging
import math # for learning rate decay

import networkx as nx # for drawing the graph - not necessary for the model, but useful for visualization
import torch.nn as nn 
import torch.nn.functional as F
import torch # above 3 for deep learning and GNNs and tensor operations
import itertools # for chaining parameters of the model and the input embedding together for optimization
# initialize logger
logging.config.fileConfig("logging.cfg") # logging configuration file
logger = logging.getLogger("root") # for logging
import random # for random seed setting
import numpy as np # numpy again
random.seed(25) 
np.random.seed(25)
torch.manual_seed(25) 
from dgl.nn import GATConv #k

class RuntimeContext(object):
    """ runtime enviroment
    """
    
    def __init__(self):
        """ initialization
        """
        # configuration initialization
        config_parser = ConfigParser() # for reading configuration file
        config_file = self.get_config_file_name() # get the configuration file name according to the command line parameters like "dev.cfg"
        config_parser.read(config_file, encoding="UTF-8") # read the configuration file
        sections = config_parser.sections() # get all sections in the configuration file, which are "coverage_information_matrix", "test_cases_results", "DL_result" and "parameters"
        
        # get the configuration parameters in the configuration file and save them as class attributes
        coverage_information_matrix_section = sections[0]
        self.covMatrix = config_parser.get(coverage_information_matrix_section, "covMatrix")
        test_cases_results_section = sections[1]
        self.error = config_parser.get(test_cases_results_section, "error")
        DL_result_section = sections[2]
        self.DL_result = config_parser.get(DL_result_section, "DL_result")
        parameters = sections[3]
        self.learning_rate = config_parser.get(parameters, "learning_rate")
        self.drop = config_parser.get(parameters, "drop")
        self.epochs_drop = config_parser.get(parameters, "epochs_drop")
        self.batch_size = config_parser.get(parameters, "batch_size")
        self.in_units = config_parser.get(parameters, "in_units")
        self.test_num = config_parser.get(parameters, "test_num")
        
    def get_config_file_name(self):
        """ get the configuration file name according to the command line parameters
        """
        argv = sys.argv
        config_type = "dev" # default configuration type
        if None != argv and len(argv) > 1 :
            config_type = argv[1]
        config_file = config_type + ".cfg"
        logger.info("get_config_file_name() return : " + config_file)
        return config_file



def FL_subject_graph():
    #This is the PDG which is hardcoded
    #But in practice slicing and PDG construction can be done by tools like Joern and the graph can be loaded from files
    runtime_context = RuntimeContext()
    g = dgl.DGLGraph()
    # add 16 nodes into the graph; nodes are labeled from 0~33
    g.add_nodes(int(runtime_context.in_units))
    # all 25 edges as a list of tuples
    edge_list = [(0, 49), (0, 56), (1, 3), (1, 5), (1, 24),(1, 50),
(2, 3), (2, 5), (2, 6), (2, 11), (2, 15),(2, 17), (2, 22),(2, 23),
(2, 24), (2, 25), (2, 26), (2, 27), (2, 29),(2, 31), (2, 33),(2, 36),
(2, 37), (2, 39), (2, 41), (2, 42), (2, 43),(2, 44), (2, 45),(2, 49),
(2, 50), (2, 52), (2, 53), (2, 54), (2, 55),(2, 56), (5, 6),(5, 7),
(5, 8), (5, 9), (5, 10), (6, 7), (7, 8),(7, 9), (9, 10),(11, 12),
(12, 13), (12, 15), (13, 14), (13, 15), (13, 16),(17, 18), (18, 19),(19, 20),
(19, 21), (20, 21), (23, 24), (27, 28), (27, 29),(27, 32), (32, 33),(34, 35),
(34, 36), (37, 38), (38, 39), (38, 40), (38, 41),(38, 42), (38, 43),(38, 44),
(38, 45), (38, 46), (38, 47), (38, 48), (38, 49),(38, 50), (38, 51),(39, 40),
(40, 41), (40, 42), (40, 43), (40, 44), (40, 45),(40, 46), (42, 45),(42, 47),
(39, 48), (47, 48),(49, 50), (49, 51), 
(22, 21), (21, 14), (14, 10), (10, 4)]
    # add edges two lists of nodes: src and dst
    src, dst = tuple(zip(*edge_list))
    g.add_edges(src, dst)
    # INUNITS = int(runtime_context.in_units) #k added self loops -> removed because made rank from 3 to 4.
    # g.add_edges(range(INUNITS), range(INUNITS)) #added selp loops
    # edges are directional in DGL; make them bi-directional
    #g.add_edges(dst, src)

    return g

def gnn_message(edges):
    # The argument is a batch of edges.
    # This computes a (batch of) message called 'msg' using the source node's feature 'h'.
    return {'msg' : edges.src['h']} # Toh basically gnn_message ka parameter edges is a batch of edges, and for each edge, we take the source node's feature 'h' and call it 'msg'. This 'msg' will be sent to the destination node in the message passing process. This thing is done by library DGL, we just need to define how to compute the message and how to reduce the messages at the destination node.
 
'''k -> For now made things worse
def gnn_reduce(nodes):
    msgs = nodes.mailbox['msg']  # (num_neighbors, feat_dim)
    weights = torch.softmax(torch.sum(msgs, dim=2), dim=1).unsqueeze(-1)
    return {'h': torch.sum(weights * msgs, dim=1)}
'''

'''k
def gnn_reduce(nodes):
    # The argument is a batch of nodes.
    # This computes the new 'h' features by summing received 'msg' in each node's mailbox.
    # here new_h = sum of all messages received by the node from its neighbors, but could do better by using mean or max instead of sum, or even using an LSTM to combine the messages in a more complex way. But for simplicity, we just use sum here. And also we can use the node's own feature together with the received messages to compute the new feature, because then one's own data won't be lost after message passing, but for simplicity, we just use the received messages here. This thing is also done by library DGL, we just need to define how to reduce the messages at the destination node to get the new node feature. The messages received by a node from its neighbors are stored in nodes.mailbox['msg'], which is a tensor of shape (num_neighbors, feature_size). So we sum them up along the first dimension (dim=1) to get a tensor of shape (feature_size,), which will be the new feature 'h' of the node after message passing.
    return {'h' : torch.sum(nodes.mailbox['msg'], dim=1)} # So gnn_reduce takes a batch of nodes, and for each node, it takes the messages received from its neighbors (which are stored in nodes.mailbox['msg']), sums them up, and calls the result 'h'. This 'h' will be the new feature of the node after message passing. The message passing process is triggered by g.update_all(gnn_message, gnn_reduce) in the GNNLayer's forward function. This means that for all edges, we compute the message using gnn_message, and then for all nodes, we reduce the messages using gnn_reduce to get the new node features.
'''
def gnn_reduce(nodes): #Added degree of normalization in message reduce
    msgs = nodes.mailbox['msg']
    deg = msgs.shape[1]  # number of neighbors
    return {'h': torch.sum(msgs, dim=1) / deg}

#----------------------------------------------------------------
# Define the GNNLayer module

class GNNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super(GNNLayer, self).__init__() #Just call the parent class's init function to initialize the module - this is standard in PyTorch when defining a new module. 
        self.linear = nn.Linear(in_feats, out_feats) # This is a linear transformation that will be applied to the node features after message passing. It takes the input feature size (in_feats) and transforms it to the output feature size (out_feats).

    def forward(self, g, inputs):
        # g is the graph and the inputs is the input node features
        # first set the node features
        #Masking is done per testcase
        g.ndata['h'] = inputs #Toh GNN ke har node ke feature vector ko hum 'h' naam ke attribute mein store karte hai, jooke provide hum hii karte hai after applying the masking that is jo jo line cover nahi hui hai unke corresponding nodes ke feature vector ko zero kar denge, aur baaki nodes ke feature vector same hii rahenge as the previous epoch. 
        # trigger message passing on all edges
        # Vese g.ndata['embed'] untouched raha hua hai, usko koi change nhi kar rha, that will be changes in main function loop only.
        g.update_all(gnn_message,gnn_reduce) #then message passing hogi
        # get the result node features
        h = g.ndata.pop('h') # After message passing, the new node features are stored in g.ndata['h'], so we pop it out to get the new node features h. This h is a tensor, which is the new feature of each node after one round of message passing and reduction. Then we will apply a linear transformation to h to get the final output of this GNN layer. The linear transformation will be applied to each node's feature vector independently, so it will transform the feature size from in_feats to out_feats for each node.
        # perform linear transformation
        return self.linear(h)

# Define a 2-layer GNN model
class GNN(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes):
        super(GNN, self).__init__()
        runtime_context = RuntimeContext()
        INUNITS = int(runtime_context.in_units)
        self.gnn1 = GNNLayer(in_feats, hidden_size)
        self.gnn2 = GNNLayer(hidden_size, num_classes)
        self.linear_2 = nn.Linear(INUNITS, 1)

    def forward(self, g, inputs):
        h = self.gnn1(g, inputs)
        h = torch.relu(h)
        h = self.gnn2(g, h)
        h = torch.transpose(h,1,0)
        h = self.linear_2(h)
        h = torch.sigmoid(h)
        return h
    # Toh in_feats is basically the feature size of each node, which is the same as the number of nodes in the graph because we are using one-hot encoding for the node features. hidden_size is the size of the hidden layer in the GNN, which is a hyperparameter that we can tune. num_classes is the size of the output feature for each node, which is 1 in our case because we want to predict a single value (the faultiness score) for each node. First we apply the first GNN layer : (INUNITS, in_feats) -> (INUNITS, hidden_size), then we apply ReLU non-linearity, then we apply the second GNN layer : (INUNITS, hidden_size) -> (INUNITS, num_classes), in our case num_classes is 1, so the output of the second GNN layer is (INUNITS, 1). Then we transpose it to (1, INUNITS) and apply a linear transformation to get (1, 1), which is the final output. We also apply sigmoid to get the output in the range of (0, 1), which can be interpreted as a whether the test case should fail or not based on the node features and the graph structure. The training process will try to minimize the loss between the predicted output and the actual test case results, this is done for all the test cases in the training data. 
    #And according to somewhere in the pdf, it is written that we do firstly iteration for entire test case suite (that means for each test case update weights once), then again run on test case suite for multiple iterations, so that the model can learn better. So in each epoch, we will iterate through all the test cases, and for each test case, we will do one step of optimization to update the model parameters. After going through all the test cases, we will have completed one epoch. We can repeat this process for multiple epochs to train the model better.
    #Also update unhi nodes ke feature ko karenge jo run hue the

'''
class GNN(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes):
        super(GNN, self).__init__()
        runtime_context = RuntimeContext()
        INUNITS = int(runtime_context.in_units)

        self.gnn1 = GATConv(in_feats, hidden_size, num_heads=1, allow_zero_in_degree=True)
        self.gnn2 = GATConv(hidden_size, num_classes, num_heads=1, allow_zero_in_degree=True)

        # final layer (same as before)
        self.linear_2 = nn.Linear(INUNITS, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, g, inputs):
        h = self.gnn1(g, inputs)
        h = h.squeeze(1)
        h = self.dropout(h)

        h = torch.relu(h)

        h = self.gnn2(g, h)
        h = h.squeeze(1)
        h = self.dropout(h)

        h = torch.transpose(h, 1, 0)   # (1, INUNITS)
        h = self.linear_2(h)           # (1, 1)
        h = torch.sigmoid(h)

        return h
'''
#------------------------------------------------------------------------

def main():
    '''
    load data of test cases and test results:
    '''
    runtime_context = RuntimeContext()
    INUNITS = int(runtime_context.in_units) #INUNITS is the number of nodes in the graph, which is also the feature size of each node because we are using one-hot encoding for the node features. This INUNITS will be used to initialize the graph and the input features for the GNN. 
    TESTNUM = int(runtime_context.test_num) # Doubt - use kyun nhi aa rha?
    
    f1 = open(runtime_context.covMatrix,'r') # The coverage information matrix is stored in a file, where each line corresponds to a test case and contains a sequence of 0s and 1s indicating whether each node (line of code) was covered by that test case or not. We will read this file and construct a matrix where each row corresponds to a test case and each column corresponds to a node, and the value is 1 if that node was covered by that test case, and 0 otherwise. This matrix will be used as the input features for the GNN, after applying masking according to the test case being trained on.
    f2 = open(runtime_context.error,'r') # The test case results are stored in another file, where each line corresponds to a test case and contains a single value indicating whether that test case passed (0) or failed (1). We will read this file and construct a vector where each element corresponds to a test case and contains the value 0 or 1. This vector will be used as the labels for training the GNN, where we want the GNN to predict the probability of failure for each test case based on the node features and the graph structure.
    f3 = open(runtime_context.DL_result,'w') # The output of the model, which is the predicted faultiness score for each node, will be written to this file. Each line in this file will correspond to a node and will contain the predicted score for that node. This can be used for fault localization, where we want to identify which nodes (lines of code) are most likely to be faulty based on the model's predictions.
    
    first_ele = True # This is just a flag to indicate whether we are reading the first line of the file or not, because for the first line we need to initialize the matrix, and for the subsequent lines we need to concatenate them as new rows to the existing matrix.
    for data in f1.readlines(): #data is a line in the file, which corresponds to a test case and contains a sequence of 0s and 1s indicating coverage of nodes. We will read each line, split it into numbers, convert them to float, and construct the matrix of input features for the GNN. Each row of this matrix corresponds to a test case, and each column corresponds to a node, with values 0 or 1 indicating whether that node was covered by that test case or not.
        data = data.strip('\n') # remove the newline character at the end of the line
        nums = data.split() # split the line into a list of strings, where each string is a number (0 or 1)
        if first_ele:
            nums = [float(x) for x in nums] # convert the list of strings to a list of floats (0.0 or 1.0)
            matrix_x = np.array(nums) # initialize the matrix_x with the first row of data
            first_ele = False
        else:
            nums = [float(x) for x in nums]
            matrix_x = np.c_[matrix_x,nums] # concatenate the new row of data as a new column to the existing matrix_x. This is because we want each row to correspond to a test case, and each column to correspond to a node, so we need to concatenate the new data as a new column. After reading all the lines, we will have a matrix of shape (number of nodes, number of test cases), so we will need to transpose it later to get the shape (number of test cases, number of nodes) for the input features of the GNN.
    f1.close() # Close the file after reading all the data.
    
    first_ele = True
    for data in f2.readlines():
        data = data.strip('\n')
        nums = data.split()
        if first_ele:
            nums = [float(x) for x in nums]
            matrix_y = np.array(nums)
            first_ele = False
        else:
            nums = [float(x) for x in nums]
            matrix_y = np.c_[matrix_y,nums]
    f2.close()

    #dimensions of matrix_x are (number of nodes, number of test cases) after the above loop, so we need to transpose it to get (number of test cases, number of nodes) for the input features of the GNN. Similarly for matrix_y, we need to transpose it to get the shape (number of test cases, 1) for the labels of the GNN.
    
    
    matrix_x = matrix_x.transpose()
    matrix_y = matrix_y.transpose()
    
    '''
    load graph:
    '''
    G = FL_subject_graph() #this function returned a dgl graph object, which is the program dependence graph (PDG) of the subject program. The graph has nodes representing lines of code and edges representing dependencies between them. This graph will be used as the structure for the GNN, where we will perform message passing along the edges to update the node features based on their neighbors. The GNN will learn to predict the faultiness score for each node based on the input features (which are masked according to the test case being trained on) and the graph structure (the dependencies between nodes).
    #Here we are hardcoding the graph structure, but in practice, we can use tools like Joern to do slicing and to extract the PDG from the source code and load it from files. 
    
    logger.info('We have %d nodes.' % G.number_of_nodes())
    logger.info('We have %d edges.' % G.number_of_edges())
    
    
    '''
    embeddings for all nodes:
    '''
    #k G.ndata['embed'] = torch.eye(INUNITS) #simply starting embeddings for all nodes as one-hot encoding, which means that each node's initial feature vector is a one-hot vector where the position corresponding to that node is 1 and the rest are 0. This is a common way to initialize node features when we don't have any other information about the nodes. The GNN will then learn to update these features based on the graph structure and the training data. The dimension of the node features is the same as the number of nodes (INUNITS) because we are using one-hot encoding. After training, the node features will be updated to contain more meaningful information for fault localization.
    

#---------------------------------------------------------------------------------
    
    '''
    draw the graph
    '''
    nx_G = G.to_networkx().to_undirected()
    pos = nx.kamada_kawai_layout(nx_G)
    nx.draw(G.to_networkx(), with_labels=True)
    '''
    initialize the network and parameters
    '''
    #k net = GNN(INUNITS, 5, 1) # Input feature size is INUNITS (number of nodes), hidden layer size is 5 (this is a hyperparameter that can be tuned), and output feature size is 1 (because we want to predict a single value for each node -> Causing dimensionaly from (INUNITS, INUNITS) to (INUNITS, 5) after the first GNN layer, and then from (5, INUNITS) to (1, INUNITS); Then transpose to (INUNITS, 1) and apply linear transformation to get (1,1) as the final output for each test case which is the probability of failure for that test case. The training process will try to minimize the loss between the predicted output and the actual test case results, this is done for all the test cases in the training data. After training, we can use the model to predict the faultiness score for each node by giving the coverage matrix = 1 for that particular line only which we are calculating the faultiness score for, and 0 for the rest of the lines, and then see which nodes have the highest predicted scores as the most likely faulty lines of code.
    net = GNN(INUNITS, 32, 1) # Input feature size is INUNITS (number of nodes), hidden layer size is 32 (this is a hyperparameter that can be tuned), and output feature size is 1 (because we want to predict a single value for each node -> Causing dimensionaly from (INUNITS, INUNITS) to (INUNITS, 32) after the first GNN layer, and then from (32, INUNITS) to (1, INUNITS); Then transpose to (INUNITS, 1) and apply linear transformation to get (1,1) as the final output for each test case which is the probability of failure for that test case. The training process will try to minimize the loss between the predicted output and the actual test case results, this is done for all the test cases in the training data. After training, we can use the model to predict the faultiness score for each node by giving the coverage matrix = 1 for that particular line only which we are calculating the faultiness score for, and 0 for the rest of the lines, and then see which nodes have the highest predicted scores as the most likely faulty lines of code.
    
    inputs = torch.FloatTensor(matrix_x) #dimesions - (number of test cases, number of nodes)
    labels = torch.FloatTensor(matrix_y) #dimensions - (number of test cases, 1)

    G.ndata['embed'] = torch.eye(INUNITS)

        
    #k1 loss_func = nn.MSELoss() # We can use mean squared error loss for regression, where we want the predicted output (the faultiness score) to be close to the actual test case result (0 or 1). The model will learn to predict a score close to 1 for test cases that fail and a score close to 0 for test cases that pass. During training, we will compute the loss between the predicted scores and the actual labels for each test case, and then backpropagate the loss to update the model parameters. After training, we can use the model to predict the faultiness score for each node and identify which nodes are most likely to be faulty based on their predicted scores.
    loss_func = nn.BCELoss()
    zero_tensor = torch.zeros(INUNITS, requires_grad=True) # used to mask the input features for the nodes that are not covered by a test case. 
    input_embed = torch.ones([INUNITS, INUNITS],requires_grad=True)


    #Hyperparameters for training - We can tune these hyperparameters to see if we can get better performance. 
    learning_rate = float(runtime_context.learning_rate)
    drop = float(runtime_context.drop)
    epochs_drop = float(runtime_context.epochs_drop)
    '''
    start training
    '''
    optimizer = torch.optim.Adam(itertools.chain(net.parameters(), [input_embed]), lr=learning_rate)

    for epoch in range(100):
        epoch_loss = 0
        #k optimizer = torch.optim.Adam(itertools.chain(net.parameters(), [input_embed]), lr=learning_rate)
        for index in range(len(labels)): # len(labels) = t -> number of test cases
            for i in range(len(inputs[index])): # len(inputs[index]) = n -> number of nodes
                if inputs[index][i] == 0:
                    input_embed[i] = zero_tensor.clone()
                else:
                    input_embed[i] = G.ndata['embed'][i].clone()
            input_embed = torch.tensor(input_embed, requires_grad=True) # requires_grad means that we want to compute gradients with respect to this tensor during backpropagation, because we want to update the input embedding for the nodes that are covered by the test case during training. 
            #k optimizer1 = torch.optim.Adam(itertools.chain(net.parameters(), [input_embed]), lr=learning_rate)
            for iteration in range(3):
                prediction = net(G, input_embed)
                loss = loss_func(prediction[0], labels[index])
                optimizer.zero_grad()
                loss.backward() #loss.backward() computes the gradients of the loss with respect to all the parameters of the model (including the input_embed) that have requires_grad=True. This will allow us to update both the model parameters and the input embedding during optimization. After calling loss.backward(), we can call optimizer.step() to update the parameters based on the computed gradients. This way, we are not only updating the model parameters but also updating the input embedding for the nodes that are covered by the test case, which can help the model learn better representations for those nodes and improve fault localization performance.
                optimizer.step()
            epoch_loss += loss.item() # loss.item() gives the scalar value of the loss, which we can accumulate to compute the average loss for the epoch. We will divide this by the number of test cases (index + 1) at the end of the epoch to get the average loss per test case for that epoch. This can be useful for monitoring the training process and seeing if the model is improving over time.
            
            for i in range(len(inputs[index])):
                if inputs[index][i] == 1:
                    G.ndata['embed'][i] = input_embed[i].clone() # After training on a test case, we update the node features in the graph for the nodes that were covered by that test case with the updated input embedding. This way, the node features in the graph will be updated iteratively as we train on each test case, and the model can learn better representations for the nodes based on the training data. This is important because the GNN will use these node features to perform message passing and make predictions, so having better node features can lead to better performance in fault localization.
                      
        epoch_loss /= (index + 1)
        if epoch%epochs_drop == 0: # if the current epoch is a multiple of epochs_drop, we will apply learning rate decay by multiplying the learning rate by a factor of drop raised to the power of the number of times we have dropped the learning rate so far (which is floor(epoch/epochs_drop)). This way, the learning rate will decrease over time, which can help the model converge better and avoid overshooting the optimal parameters. We can tune the drop factor and epochs_drop to see how it affects the training process and the final performance of the model.
            learning_rate = learning_rate * math.pow(drop,math.floor((epoch)/epochs_drop))
    
        logger.info('Epoch %d | Loss: %.4f' % (epoch, epoch_loss))
    
    
    """
    get fault localization result
    """   
    test_input = torch.eye(INUNITS)
    for index in range(len(test_input)):
        input_embed = nn.Embedding(INUNITS, INUNITS).weight
        for i in range(len(test_input[index])):
                if test_input[index][i] == 0:
                    input_embed[i] = 0
                else:
                    input_embed[i] = G.ndata['embed'][i]
        prediction = net(G, input_embed)
        loss = loss_func(prediction[0], torch.tensor([1.]))
        f3.write(str(prediction.item()))
        f3.write('\n')
        
if __name__ == "__main__":
    main()
