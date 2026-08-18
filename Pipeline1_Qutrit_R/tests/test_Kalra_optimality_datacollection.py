import qutrit_exact_synthesisR as qr
import householder_search as hs
import instantiations as ins
import numpy as np
import random
from instantiations import (
    H, S, IDENTITY,
    f_of, topleft
)
import pandas as pd
#STRESS TEST WITHOUT HH ==================================================================================================#


# construct random matrix M from arbitrary word in <H,S,R>
# because of algebraic equality (Kalra) this is equivalent to checking synthesis works for any unitary over ring R = Z[w,1/3]
#parameters: max word length

max_length = 100
random.seed(9713448162)

def construct_M(word_length=None, min_len=5, max_len=max_length):
    """
    Random element of U(3, R3,chi) = Clifford+R (Corollary 5.8),
    built as a random word over the generators.
    word_length=None -> random length each call, for varied sde coverage.
    """
    if word_length is None:
        word_length = random.randint(min_len, max_len)
    
    R_count = 0

    M = IDENTITY
    for _ in range(word_length):
        choice = random.choice(["H", "S", "R"])
        if choice == "H":
            M = ins.mult2(H, M)
        elif choice == "S":
            M = ins.mult2(S, M)
        elif choice == "R":
            R_count += 1
            M = ins.mult2(ins.R_gate(1), M)

    sde = f_of(topleft(M))

    return (word_length, M, R_count, sde)

#print(construct_M())

#does it work for one matrix?

#print(qr.CR_decomposition(construct_M()[1]))

#yep! now lets do a larger batch and collect some data :)


def large_batch_data(trials):
    #input data collectors

    input_word_lengths = []
    input_matrices = []
    input_R_counts = []
    input_sdes = []

    output_word_lengths = []
    output_R_counts =[]
    output_words = []

    for _ in range(trials):

        #data from alg input
        input_info = construct_M()

        input_word_length = input_info[0]
        rand_matrix = input_info[1]
        input_R_count = input_info[2]
        input_sde = input_info[3]

        input_word_lengths.append(input_word_length)
        input_matrices.append(rand_matrix)
        input_R_counts.append(input_R_count)
        input_sdes.append(input_sde)

        #data from alg output
        result = qr.CR_decomposition(rand_matrix)

        output_word = result[0]
        output_word_length = len(output_word)
        output_R_count = result[1]

        output_words.append(output_word)
        output_word_lengths.append(output_word_length)
        output_R_counts.append(output_R_count)

    return (input_word_lengths, input_matrices, input_R_counts, input_sdes, output_word_lengths, output_R_counts, output_words)


def large_batch_data(trials):
    #input data collectors

    input_word_lengths = []
    input_matrices = []
    input_R_counts = []
    input_sdes = []

    output_word_lengths = []
    output_R_counts_body = []
    output_R_counts_tail = []
    output_words = []

    for _ in range(trials):

        #data from alg input
        input_info = construct_M()

        input_word_length = input_info[0]
        rand_matrix = input_info[1]
        input_R_count = input_info[2]
        input_sde = input_info[3]

        input_word_lengths.append(input_word_length)
        input_matrices.append(rand_matrix)
        input_R_counts.append(input_R_count)
        input_sdes.append(input_sde)

        #data from alg output
        result = qr.CR_decomposition(rand_matrix)

        output_word = result[0]
        output_word_length = len(output_word)
        output_R_count_body = result[1]
        output_R_count_tail = result[2]

        output_words.append(output_word)
        output_word_lengths.append(output_word_length)
        output_R_counts_body.append(output_R_count_body)
        output_R_counts_tail.append(output_R_count_tail)

    return (input_sdes, output_R_counts_body, output_R_counts_tail)

#references for myself:
#input word lengths = [0]
#input matrices = [1]
#input R count = [2]
#input sdes = [3]
#output word lengths = [4]
#output R count = [5]
#output words = [6]

# #function for making a data frame depending on the columns i want
def make_table(list1, list2, col1, col2):
    df = pd.DataFrame({col1: list1, col2: list2})
    return df

data = large_batch_data(10000)

# #SAMPLING ANALYSIS:

# #input sde by input word length (does sampling a higher word lengths actually increase sde complexity of matrix being tested?)
inSDE_by_inWL = make_table(data[3], data[0], "Input SDE", "Input Word Length")
inSDE_by_inWL.to_csv("inSDE_by_inWL.csv", index=False)

# # #distribution of sdes
inSDE = pd.DataFrame({"Input SDE": data[3]})
inSDE.to_csv("inSDE.csv", index=False)

# # #output word lengths x output R counts (sanity check to make sure these do scale linearly)
outR_by_WL = make_table(data[4], data[5], "Output Word Length", "Output R Count")
outR_by_WL.to_csv("outR_by_WL.csv", index=False)


# # #KALRA ALG ANALYSIS:

# # #input word lengths by output word lengths (is normal form length-optimal?)
inWL_by_outWL = make_table(data[0],data[4], "Input Word Length", "Output Word Length")
inWL_by_outWL.to_csv("inWL_by_outWL.csv",index=False)


# # #input R counts by output R counts (is normal form R-optimal?)
inR_by_outR = make_table(data[2], data[5], "Input R Count", "Output R Count")
inR_by_outR.to_csv("inR_by_outR.csv",index=False)

# # #input sde by output word length (len(word) = c*sde + K?, aka is per-step gate cost constant across all reductions)
inSDE_by_outWL = make_table(data[3],data[4], "Input SDE", "Output Word Length")
inSDE_by_outWL.to_csv("inSDE_by_outWL.csv", index=False)

# # #input sde by output R count (output R < sde? aka,
# # # is the algorithm actually correct that each sde reduction step only costs at most one R? )
# # # also out of curiousity: let's check ratio of R count to sde  (bc like how often does a reduction step even require a power of R?)

ratio_R_to_sde = [r / s if s != 0 else None for r, s in zip(data[5], data[3])]

inSDE_by_outR = pd.DataFrame({
    "Input SDE": data[3],
    "Output R Count": data[5],
    "R/SDE Ratio": ratio_R_to_sde
})
inSDE_by_outR.to_csv("inSDE_by_outR.csv", index=False)

#input R to input WL, to compare w outputs
inR_by_inWL = make_table(data[2], data[0], "Input R Count", "Input Word Length")
inR_by_inWL.to_csv("inR_by_inWL.csv", index=False)

#input SDE to output R counts (body + tail)
inSDE_by_outR_BT = pd.DataFrame({
    "Input SDE": data[0],
    "Output R Count (Body)": data[1],
    "Output R Count (Tail)": data[2]
})
inSDE_by_outR_BT.to_csv("inSDE_by_outR_BT.csv", index=False)
