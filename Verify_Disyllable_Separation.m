function results = Verify_Disyllable_Separation(varargin)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ------ LEMMA 14: UNIQUENESS OF APPENDED INVERTIBLE DISYLLABLE  ------ %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% Look at Lemma 14 in the proof---we want to test if:
%   K_odd^B  intersect K_odd^B'  = empty,
%   K_even^B intersect K_even^B' = empty
% for every (400 choose 2) = 79800 disyllabic pairings
%
% For each B_i ~= B_j, the entries of R are treated as unknowns in the ring
% Z[omega] / <chi^5> where the decoding conditions are solved as one finite
% linear-congruence problem
%
% For the ring, let x = x0 + x1*chi + x2*chi^2 + x3*chi^3  (mod pi^5),
% where x0 is mod25, x1,x2,x3 are mod5, and pi^4 = -5. Hence a 5x5 matrix R
% contributes 25 (25 entries/residue), 75 for mod25 and mod5, respectively
%
% Doing results = Verify_Disyllable_Separation(); runs entire program
%
% Optional args e.g. ...Separation('Parity', 'odd', 'Max'Pairs, 100); 
%   'Parity'          : 'both' (default), 'odd', or 'even'
%   'MaxPairs'        : max # of unordered pairs to test (default: them all)
%   'StopOnCollision' : stop if lemmma fails             (default: true)
%   'ProgressEvery'   : print progress every N pairs     (default: 100)
%   'PairStart'       : pair index at which to start     (default: 1)
%
% Output is a struct "results" with fields, see below for details
%   .all_pass, .odd_pass, .even_pass
%   .pairs_checked
%   .total_pairs (should be 79800)
%   .collisions
%   .elapsed_seconds (I wanted to see time for reproducibility purposes)
%   .candidates
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    % Decodes input args (see fxn below)
    opts = parse_options(varargin{:});
    startTimer = tic;

    fprintf('\n============================================================\n');
    fprintf('Lemma 14: Verify Disyllable Separation\n');
    fprintf('Parity: %s\n', opts.Parity);
    fprintf('============================================================\n\n');

    % Gather what should be 400 disyllables, distinct by Lemma 2
    [candidates, constants] = build_disyllable_candidates();
    nCandidates = numel(candidates);
    totalPairs  = nCandidates * (nCandidates - 1) / 2; % (400 choose 2)
    
    % Sanity check
    fprintf('Built %d ordinary disyllables and chi^2 B^{-1} mod chi^5.\n', ...
            nCandidates);
    fprintf('Total unordered pairs: %d\n\n', totalPairs);

    % Initialize R remainder matrix with 'layout'
    layout   = variable_layout();

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%% Explanation of Initializing the Input/Output Blocks %%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % We have 4 blocks, two for evens and two for odds. Let E = B^(-1)
    % Then for odd and even M and N, we know that M, N satisfy Lemma 7
    % conditions, which we encode in the input blocks
    %
    % But then EM, EN also must satisfy Lemma 7 IF! E is the correct B^(-1)
    % to append to. Lemma 12 indicates the correct conditions to test,
    % which we encode in the output blocks
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Let R = R_(0) + chi R_(1) + chi^2 R_(2)...
    % Translate parity invariants into linear eqns over F_5
    % See [[EVEN]] input block below for a detailed explanation
    % Odd: Have A_R r + A_lambda_i lambda i + A_lambda_j lambda_j = c
        % Then Input block is [A_R 0 0]x_odd = c, last 2 for output vars
    baseOdd  = build_odd_input_block(layout, constants);

    % Even has 25 eqns each from R_(0), (BR)_(0), (BR)_(1), (JR)_(0), (JR)_(1)
    % x = [r b kappa a'_i c'_i b'_i kappa'_i a'_j c'_j b'_j kappa'_j] as unknowns
        % Note R matrix has 4 residues x 25 entries = 100 unknowns
        % The INPUT block has 102 entries: 100 from R, then b, kappa
        % Yet 5 conditions * 25 entries = 125 unknowns
        % So have A_R = 125 x 100, where 1 row = all 100 entries of R that
        % encodes 1 condition e.g. row 23 for 23th entry of R_(0)
        % Thus we have [A_R A_b A_kappa 0 0 ...]x = c
            % At the end, there's 6 zero cols for the output vars later
    baseEven = build_even_input_block(layout, constants);

    % Initialize output blocks
    oddBlocks  = cell(1, nCandidates);
    evenBlocks = cell(1, nCandidates);

    % See [[EVEN]] above for detailed explanation of these block structures
    for q = 1:nCandidates
        oddBlocks{q}  = build_odd_output_block(candidates(q).E, layout, constants);
        evenBlocks{q} = build_even_output_block(candidates(q).E, layout, constants);
    end
    fprintf('Candidate blocks complete.\n\n');

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Initialize
    collisions = struct('parity', {}, 'i', {}, 'j', {}, ...
                        'label_i', {}, 'label_j', {}, ...
                        'affine_particular_mod5', {}, ...
                        'projected_leading_values', {});

    oddPass         = true;
    evenPass        = true;
    pairsChecked    = 0;
    globalPairIndex = 0;
    stopNow         = false;

    % Now test all (400 choose 2) candidates
    for i = 1:(nCandidates - 1)
        if stopNow
            break
        end

        for j = (i + 1):nCandidates

            % Only keeps track of last pair index tested
            globalPairIndex = globalPairIndex + 1;

            % Optional args to test certain indices
            if globalPairIndex < opts.PairStart
                continue
            end
            if pairsChecked >= opts.MaxPairs
                stopNow = true;
                break
            end

            % If start/stop indices specified, should return stop - start
            pairsChecked = pairsChecked + 1;

            % Default .Parity = 'both', test odd cases
            if strcmp(opts.Parity, 'both') || strcmp(opts.Parity, 'odd')
                [hasCollision, witness, values] = ...
                    test_odd_pair(baseOdd, oddBlocks{i}, oddBlocks{j}, layout);

                % If there's a nontrivial intersection, FAIL odd test
                % Encode disyllable pair that failed
                if hasCollision
                    oddPass = false;
                    collisions(end + 1) = make_collision( ...
                        'odd', i, j, candidates, witness, values);
                    print_collision(collisions(end));

                    % Recall default is TRUE, so stops if ONE test fails
                    if opts.StopOnCollision
                        stopNow = true;
                        break
                    end
                end
            end

            % Repeats code for even cases
            if strcmp(opts.Parity, 'both') || strcmp(opts.Parity, 'even')
                [hasCollision, witness, values] = ...
                    test_even_pair(baseEven, evenBlocks{i}, evenBlocks{j}, layout);

                if hasCollision
                    evenPass = false;
                    collisions(end + 1) = make_collision( ...
                        'even', i, j, candidates, witness, values);
                    print_collision(collisions(end));

                    if opts.StopOnCollision
                        stopNow = true;
                        break
                    end
                end
            end

            % .ProgressEvery default is 100, so says for every other 100
            % pairs checked, print this so that I don't get too impatient
            if opts.ProgressEvery > 0 && mod(pairsChecked, opts.ProgressEvery) == 0
                elapsed = toc(startTimer);
                fprintf(['Checked %d pair(s) in this run; global pair %d/%d; ' ...
                         'elapsed %.1f s.\n'], ...
                        pairsChecked, globalPairIndex, totalPairs, elapsed);
            end
        end
    end

    elapsedSeconds = toc(startTimer);

    % If arg has 'odd', skip testing evens, and vice versa
    if strcmp(opts.Parity, 'odd')
        evenPass = true;
    elseif strcmp(opts.Parity, 'even')
        oddPass = true;
    end

    % TRUE if no intersections at all for odds and evens
    allPass = oddPass && evenPass && isempty(collisions);

    fprintf('\n============================================================\n');
    fprintf('Pairs checked in this run: %d\n', pairsChecked);
    fprintf('Odd separation:  %s\n', pass_string(oddPass));
    fprintf('Even separation: %s\n', pass_string(evenPass));
    fprintf('Overall:         %s\n', pass_string(allPass));
    fprintf('Elapsed: %.1f seconds\n', elapsedSeconds);
    fprintf('============================================================\n\n');

    results.all_pass               = allPass;          % True for all words?
    results.odd_pass               = oddPass;          % True for odd words?
    results.even_pass              = evenPass;         % True for even words?

    % Say we started at pair index 10000 and we test at most 500 pairs
    % Then pairs_checked = 500, globalPairIndex = 10500
    % If run entire thing, should be (400 choose 2) for both
    results.pairs_checked          = pairsChecked;
    results.global_last_pair_index = globalPairIndex;
    results.total_pairs            = totalPairs;       % (400 choose 2) always
    results.collisions             = collisions;       % If false, what failed it?
    results.elapsed_seconds        = elapsedSeconds;   % Duration of algorithm
    results.options                = opts;             % Saves input args, if any
    results.candidates = rmfield(candidates, {'B', 'E'}); % Saves m1, n1, m2, n2, label
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ----------- HELPER FUNCTIONS 1: Test each disyllabic pair ----------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Both fxns ask: is there residue R that satisfies the input parity
% invariant and can be decoded by distinct B_i and B_j, a.k.a. do they
% share the 1st 100 variables that encodes R

% Recall x_odd = [r lambda_i lambda_j]^T with 102 variables
function [hasCollision, witness, projectedValues] = ...
    test_odd_pair(base, blockI, blockJ, layout)

    % R_(0) is 1:25 stored mod25; R_(1), R_(2), R_(3) is 26:100 mod 5
    n = layout.nOdd;
    varMods = [layout.rVarMods, 5, 5];

    % mod25 conditions BER = JER = 0 mod chi^5
    % B_i, B_j stacked as R must satisfy both tests
    A25 = [blockI.A25R, zeros(size(blockI.A25R, 1), 2); ...
           blockJ.A25R, zeros(size(blockJ.A25R, 1), 2)];
    b25 = [blockI.b25; blockJ.b25];

    % mod5 conditions 
    % [base.A5R, 0, 0] has R satisfy odd input invariants
    % [blockI.A5R, blockI.lambda5, 0] has B_iR = chi^3 lambda_i J
    % [blockI.A5R, 0, blockJ.lambda5] has B_jR = chi^3 lambda_j J
    % A.k.a. R in I_odd, K_Bi^(odd), K_Bj^(odd)
    A5 = [base.A5R, zeros(size(base.A5R, 1), 2); ...
          blockI.A5R, blockI.lambda5, zeros(size(blockI.A5R, 1), 1); ...
          blockJ.A5R, zeros(size(blockJ.A5R, 1), 1), blockJ.lambda5];
    b5 = [base.b5; blockI.b5; blockJ.b5];

    % Sanity check
    assert(size(A25, 2) == n && size(A5, 2) == n);

    % Solves x = x_particular + Nt, t in F_5^d
    % nullBasis gives all directions while remaining a soln
    % feasible = TRUE means a soln exist (which would disprove Lemma 12)
    [particular, nullBasis, feasible] = ...
        solve_mixed_congruences(A25, b25, A5, b5, varMods);

    if ~feasible
        hasCollision = false;
        witness = [];
        projectedValues = zeros(0, 2);
        return
    end

    % Linear eqns allow lambda_i = 0 or lambda_j = 0
    % But solns only exist if lambda_i and lambda_j isn't 0
    lambdaIndices = [layout.oddLambdaI, layout.oddLambdaJ];
    [hasCollision, projectedValues, witness] = ...
        affine_projection_has_all_nonzero(particular, nullBasis, lambdaIndices);
end

% Recall x_even = [r b kappa a'_i c'_i b'_i kappa'_i a'_j c'_j b'_j kappa'_j]
function [hasCollision, witness, projectedValues] = ...
    test_even_pair(base, blockI, blockJ, layout)

    n = layout.nEven;
    varMods = [layout.rVarMods, repmat(5, 1, 11)];

    % mod25 conditions; b25 means R must satisfy both conditions below
    % [blockI.A25R, 0, ..., 0 blockI.kappa25, 0, 0, 0, 0] is B_cal E_i R = chi^4 kappa_i J
    % [blockI.A25R, 0, ..., 0, blockJ.kappa25]            is B_cal E_j R = chi^4 kappa_j J 
    A25 = [blockI.A25R, zeros(size(blockI.A25R, 1), 3), ...
                         zeros(size(blockI.A25R, 1), 3), blockI.kappa25, ...
                         zeros(size(blockI.A25R, 1), 4); ...
           blockJ.A25R, zeros(size(blockJ.A25R, 1), 10), blockJ.kappa25];
    b25 = [blockI.b25; blockJ.b25];

    % mod 5 conditions
    % [base.A5R, base.inputKappa5, 0, ..., 0] encodes even input invariants
    % [blockI.A5R, 0, 0, 0, blockI.A5, blockI.b5col, blockI.kappa5]
        % encodes E_iR = chi^3(aB_cal + bJ) mod chi^4, 
        % BE_iR = chi^4 kappa J mod chi^5, and JE_iR = 0
        % Does same for B_j via blockJ
    A5 = [base.A5R, base.inputC5, base.inputB5, base.inputKappa5, ...
                      zeros(size(base.A5R, 1), 8); ...
          blockI.A5R, zeros(size(blockI.A5R, 1), 3), ...
                       blockI.a5, blockI.c5, blockI.b5col, blockI.kappa5, ...
                       zeros(size(blockI.A5R, 1), 4); ...
          blockJ.A5R, zeros(size(blockJ.A5R, 1), 7), ...
                       blockJ.a5, blockJ.c5, blockJ.b5col, blockJ.kappa5];
    b5 = [base.b5; blockI.b5; blockJ.b5];

    assert(size(A25, 2) == n && size(A5, 2) == n);

    % Again, solve the system of congruences
    [particular, nullBasis, feasible] = ...
        solve_mixed_congruences(A25, b25, A5, b5, varMods);

    if ~feasible
        hasCollision = false;
        witness = [];
        projectedValues = zeros(0, 5);
        return
    end

    % A valid even collision requires c, a'_i, c'_i, a'_j, c'_j all nonzero
    nonzeroIndices = [layout.evenInputC, layout.evenAI, layout.evenCI, ...
                      layout.evenAJ, layout.evenCJ];
    [hasCollision, projectedValues, witness] = ...
        affine_projection_has_all_nonzero(particular, nullBasis, nonzeroIndices);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ---------- HELPER FUNCTIONS 2: Make input/output residues ----------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% [[INPUTS]] Encode Lemma 7/9, [[OUTPUTS]] encode Lemma 12
% Recall R_(0) = lambda J, B_cal R_(0) = B_cal R_(1) = JR_(0) = JR_(1) = 0
% Or more simply, B_cal R = 0 mod chi^2
function base = build_odd_input_block(layout, constants)
    nR = layout.nR;
    A5 = zeros(0, nR);
    b5 = zeros(0, 1);

    % As lambda isn't 0, scale R by lambda^(-1), thus R_(0) = J
    % Essentially does r0.ij = 1mod5 for all entries
    for i = 1:5
        for j = 1:5
            row = zeros(1, nR);
            row(layout.idx0(i, j)) = 1;
            [A5, b5] = append_mod5(A5, b5, row, 1);
        end
    end

    % Let F = B_cal or J
    % 1st and 2nd product row sets (FR)_(0)ij and (FR)_(1)ij = 0
    fixedMatrices = {constants.BcalRing, constants.JRing};
    for q = 1:numel(fixedMatrices)
        F = fixedMatrices{q};
        for i = 1:5
            for j = 1:5
                [A5, b5] = append_mod5(A5, b5, ...
                    product_row(F, i, j, 0, false, layout), 0);
                [A5, b5] = append_mod5(A5, b5, ...
                    product_row(F, i, j, 1, false, layout), 0);
            end
        end
    end

    base.A5R = A5;
    base.b5 = b5;
end

% Recall R_(0) = aU + cV + bJ. Normalize a = 1, so R_(0) = U + cV + bJ
function base = build_even_input_block(layout, constants)
    nR          = layout.nR;
    A5          = zeros(0, nR);
    b5          = zeros(0, 1);
    inputC5     = zeros(0, 1);
    inputB5     = zeros(0, 1);
    inputKappa5 = zeros(0, 1);

    % As a isn't 0, scale R by a^(-1), thus R_(0) = U + a^(-1)cV + a^(-1)bJ
    % append_even_input_row stores (row)R + (r0w)c + (coeff)b
    % Thus does r0.ij - cV_ij - bJ_ij = U_ij
    % A.k.a. R_(0) = U + cV + bJ since c, b unknowns anyway
    for i = 1:5
        for j = 1:5
            row = zeros(1, nR);
            row(layout.idx0(i, j)) = 1;
            [A5, b5, inputC5, inputB5, inputKappa5] = append_even_input_row( ...
                A5, b5, inputC5, inputB5, inputKappa5, row, ...
                -constants.V(i, j), -constants.J(i, j), 0, constants.U(i, j));
        end
    end

    % Bcal R = chi kappa J mod chi^2.
    % 1st product row sets (B_cal R)_(0)ij = 0
    % 2nd product row Sets (B_cal R)_(1)ij - kappa J_ij = = 0, J_ij = 1
    for i = 1:5
        for j = 1:5
            [A5, b5, inputC5, inputB5, inputKappa5] = append_even_input_row( ...
                A5, b5, inputC5, inputB5, inputKappa5, ...
                product_row(constants.BcalRing, i, j, 0, false, layout), ...
                0, 0, 0, 0);
            [A5, b5, inputC5, inputB5, inputKappa5] = append_even_input_row( ...
                A5, b5, inputC5, inputB5, inputKappa5, ...
                product_row(constants.BcalRing, i, j, 1, false, layout), ...
                0, 0, -constants.J(i, j), 0);
        end
    end

    % 1st, 2nd product_row sets (JR)_(0)ij = (JR)_(1)ij = 0
    for i = 1:5
        for j = 1:5
            [A5, b5, inputC5, inputB5, inputKappa5] = append_even_input_row( ...
                A5, b5, inputC5, inputB5, inputKappa5, ...
                product_row(constants.JRing, i, j, 0, false, layout), ...
                0, 0, 0, 0);
            [A5, b5, inputC5, inputB5, inputKappa5] = append_even_input_row( ...
                A5, b5, inputC5, inputB5, inputKappa5, ...
                product_row(constants.JRing, i, j, 1, false, layout), ...
                0, 0, 0, 0);
        end
    end

    base.A5R = A5;
    base.b5 = b5;
    base.inputC5 = inputC5;
    base.inputB5 = inputB5;
    base.inputKappa5 = inputKappa5;
end

% Encodes Lemma 11 [[ODD]] conditions for the new residues ER_(0), (1)
function block = build_odd_output_block(E, layout, constants)
    nR = layout.nR;
    A25R = zeros(0, nR);
    b25 = zeros(0, 1);
    A5R = zeros(0, nR);
    b5 = zeros(0, 1);
    lambda5 = zeros(0, 1);

    % Lemma 11 odd: ER = chi^3 lambda' J mod chi^4
    % Says for chi^0 -> chi^2, have 0, else encode ER - J = 0 for chi^3
    for i = 1:5
        for j = 1:5
            for component = 0:2
                [A5R, b5, lambda5] = append_output_mod5_row( ...
                    A5R, b5, lambda5, ...
                    product_row(E, i, j, component, false, layout), 0, 0);
            end

            [A5R, b5, lambda5] = append_output_mod5_row( ...
                A5R, b5, lambda5, ...
                product_row(E, i, j, 3, false, layout), ...
                -constants.J(i, j), 0);
        end
    end

    % Lemma 11 odd: Bcal ER = 0 mod chi^5 and JER = 0 mod chi^5
    % fixedProducts as B_cal, J, E are knowns (though there's 400 E's lol)
    fixedProducts = {ring_mat_mul(constants.BcalRing, E), ...
                     ring_mat_mul(constants.JRing, E)};

    for q = 1:numel(fixedProducts)
        F = fixedProducts{q};
        for i = 1:5
            for j = 1:5
                [A25R, b25] = append_mod25(A25R, b25, ...
                    product_row(F, i, j, 0, true, layout), 0);

                for component = 1:3
                    [A5R, b5, lambda5] = append_output_mod5_row( ...
                        A5R, b5, lambda5, ...
                        product_row(F, i, j, component, false, layout), 0, 0);
                end
            end
        end
    end

    block.A25R = A25R;
    block.b25 = b25;
    block.A5R = A5R;
    block.b5 = b5;
    block.lambda5 = lambda5;
end

% Encodes Lemma 11 [[EVEN]] conditions for the new residues ER_(0), (1)
function block = build_even_output_block(E, layout, constants)
    nR = layout.nR;
    A25R = zeros(0, nR);
    b25 = zeros(0, 1);
    kappa25 = zeros(0, 1);
    A5R = zeros(0, nR);
    b5 = zeros(0, 1);
    a5 = zeros(0, 1);
    c5 = zeros(0, 1);
    b5col = zeros(0, 1);
    kappa5 = zeros(0, 1);

    % Lemma 11 even: ER = chi^3(a'U + c'V + b'J)mod chi^4
    % Again, have 0 for chi^0 -> chi^2, then encode chi^3
    for i = 1:5
        for j = 1:5
            for component = 0:2
                [A5R, b5, a5, c5, b5col, kappa5] = append_even_output_mod5_row( ...
                    A5R, b5, a5, c5, b5col, kappa5, ...
                    product_row(E, i, j, component, false, layout), ...
                    0, 0, 0, 0, 0);
            end

            [A5R, b5, a5, c5, b5col, kappa5] = append_even_output_mod5_row( ...
                A5R, b5, a5, c5, b5col, kappa5, ...
                product_row(E, i, j, 3, false, layout), ...
                -constants.U(i, j), -constants.V(i, j), ...
                -constants.J(i, j), 0, 0);
        end
    end

    % Lemma 11 even: B_cal ER = chi^4 kappa J mod chi^5
    % With chi^4 = -5 mod chi^5, it's c0 + 5 kappa J = 0mod25
    % Rest of chi^1 -> chi^3 terms set to 0
    BE = ring_mat_mul(constants.BcalRing, E);
    for i = 1:5
        for j = 1:5
            [A25R, b25, kappa25] = append_even_output_mod25_row( ...
                A25R, b25, kappa25, ...
                product_row(BE, i, j, 0, true, layout), ...
                5 * constants.J(i, j), 0);

            for component = 1:3
                [A5R, b5, a5, c5, b5col, kappa5] = append_even_output_mod5_row( ...
                    A5R, b5, a5, c5, b5col, kappa5, ...
                    product_row(BE, i, j, component, false, layout), ...
                    0, 0, 0, 0, 0);
            end
        end
    end

    % Lemma 11 even: JER = 0 mod chi^5
    % A.k.a. set R_(i) = 0 for all components
    JE = ring_mat_mul(constants.JRing, E);
    for i = 1:5
        for j = 1:5
            [A25R, b25, kappa25] = append_even_output_mod25_row( ...
                A25R, b25, kappa25, ...
                product_row(JE, i, j, 0, true, layout), 0, 0);

            for component = 1:3
                [A5R, b5, a5, c5, b5col, kappa5] = append_even_output_mod5_row( ...
                    A5R, b5, a5, c5, b5col, kappa5, ...
                    product_row(JE, i, j, component, false, layout), ...
                    0, 0, 0, 0, 0);
            end
        end
    end

    block.A25R = A25R;
    block.b25 = b25;
    block.kappa25 = kappa25;
    block.A5R = A5R;
    block.b5 = b5;
    block.a5 = a5;
    block.c5 = c5;
    block.b5col = b5col;
    block.kappa5 = kappa5;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% HELPER FUNCTIONS 3: Gaussian Elimination over F_5 for mod25 and mod 5 %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Solve A_25 x = b_25 mod 25 and A_5 x = b_5 mod 5
function [particular, nullBasis, feasible] = ...
    solve_mixed_congruences(A25, b25, A5, b5, varMods)

    % STEP 0: Initialize and prep variables
    % n = 102 for odds, 111 for evens
    n = numel(varMods);

    % Clean up
    A25 = mod(round(A25), 25);
    b25 = mod(round(b25(:)), 25);
    A5 = mod(round(A5), 5);
    b5 = mod(round(b5(:)), 5);

    % Initialize the mod25 and mod5 congruences
    if isempty(A25)
        A25 = zeros(0, n);
        b25 = zeros(0, 1);
    end
    if isempty(A5)
        A5 = zeros(0, n);
        b5 = zeros(0, 1);
    end

    % Take G, H as the mod25, mod5 congruence, respectively
    G = [mod(A25, 5); A5];
    h = [mod(b25, 5); b5];

    % [[STEP 1]]: See mod25 also hold mod5
    % Solves [A25mod5 \\ A5]x = [b25mod5 \\ b5]mod5
    % Solns have form x = x_0 + Nt
    [x0, N, stage1Feasible] = gf5_affine_solve(G, h);

    % If no soln mod 5, stop fxn as there's no soln mod 25
    if ~stage1Feasible
        particular = [];
        nullBasis = [];
        feasible = false;
        return
    end

    % If there's no mod25 conditions, then that's it--stop fxn
    if isempty(A25)
        particular = x0;
        nullBasis = N;
        feasible = true;
        return
    end

    % [[STEP 2]] For coordinates in mod25, there can be another base 5 
    % digit to make x = x0 + Nt + 5v. Lift G to mod25 and solve again.
    % See proof of Lemma 14 for more details!

    % Defines residual = (b_25 - A_25 x_0)/5 mod5
    difference = b25 - A25 * x0;
    if any(mod(difference, 5) ~= 0)
        error('b_25 - A_25*x0 should have been divisible by 5.');
    end
    rhsLift = mod(difference / 5, 5);

    % Defines C_t = A_25 N /5 mod5
    if isempty(N)
        Ct = zeros(size(A25, 1), 0);
    else
        AN = A25 * N;
        if any(mod(AN(:), 5) ~= 0)
            error('A25*N is not divisible by 5.');
        end
        Ct = mod(AN / 5, 5);
    end

    % Lift mod25 eqn back into mod25 by dividing by 5, then turn to mod5
    indices25  = find(varMods == 25);
    Cv         = mod(A25(:, indices25), 5);
    liftMatrix = [Ct, Cv];

    % Use rref again over F_5 to solve mod25
    [liftParticular, liftNull, stage2Feasible] = ...
        gf5_affine_solve(liftMatrix, rhsLift);

    % If no soln "mod25," then stop fxn as there's no soln 
    if ~stage2Feasible
        particular = [];
        nullBasis = [];
        feasible = false;
        return
    end

    % If there's a soln, attach soln appropriately
    nT         = size(N, 2);
    t0         = liftParticular(1:nT);
    particular = mod(x0 + N * t0, 5);

    % Record basis of nullspace via Gaussian Elimination over F_5
    if isempty(liftNull)
        nullBasis = zeros(n, 0);
    else
        liftNullT = liftNull(1:nT, :);
        nullBasis = mod(N * liftNullT, 5);
        nullBasis = gf5_column_basis(nullBasis);
    end

    feasible = true;
end

% Gaussian Elimination for a system of congruences over F_5
% Because we have b, unlike gf5_rref(A), this is for a INhomogeneous system
% Additionally, we want affine solns, not an independent col basis
%
% [[EX]]: Say we have x1 + 4x3 + 3, x2 + 2x3 + 1
% For particular, we have [x1 x2 x3] = [3 1 0]
% Then homo system is x1 + 4x3 = 0, x2 + 2x3 = 0
% With free x3 = 1, then x1 = -4 = 1mod5, x2 = -2 = 3mod5
% Thus, null basis vector is n = [1 3 1]
function [particular, nullBasis, feasible] = gf5_affine_solve(A, b)

    % Clean inputs
    A = mod(round(A), 5);
    b = mod(round(b(:)), 5);

    % Builds augmented matrix [A|b] for gaussian elimination
    [m, n] = size(A);
    augmented = [A, b];
    pivotColumns = zeros(1, min(m, n)); % should identify independent cols
    pivotCount = 0;
    row       = 1;
    inverses  = [0, 1, 3, 2, 4]; % (01234)^(-1) = (01324)

    % This is actual gaussian elimination to obtain RREF
    % See gf5_rref(A) for detailed comments below---copy and paste
    for column = 1:n
        if row > m
            break
        end

        pivotOffset = find(augmented(row:m, column) ~= 0, 1, 'first');
        if isempty(pivotOffset)
            continue
        end

        pivotRow = row + pivotOffset - 1;
        if pivotRow ~= row
            augmented([row, pivotRow], :) = augmented([pivotRow, row], :);
        end

        pivotValue = augmented(row, column);
        augmented(row, :) = mod( ...
            inverses(pivotValue + 1) * augmented(row, :), 5);

        factors = augmented(:, column);
        factors(row) = 0;
        augmented = mod(augmented - factors * augmented(row, :), 5);

        pivotCount = pivotCount + 1;
        pivotColumns(pivotCount) = column;
        row = row + 1;
    end

    % Trim pivot cols to what was actually pivoted
    pivotColumns = pivotColumns(1:pivotCount);

    % If there's a row of form [0 ... 0|c], c not 0, then impossible
    % As that implies 0 = c mod5, thus no soln exists
    for r = (pivotCount + 1):m
        if all(augmented(r, 1:n) == 0) && augmented(r, n + 1) ~= 0
            particular = [];
            nullBasis  = [];
            feasible   = false;
            return
        end
    end

    % Each col is a pivot or free col, so get non-pivot = free cols
    freeColumns = setdiff(1:n, pivotColumns, 'stable');

    % Nab particular soln by setting free variables to 0
    % Thus, pivot vars are assigned to the RHS
    particular  = zeros(n, 1);
    for r = 1:pivotCount
        particular(pivotColumns(r)) = augmented(r, n + 1);
    end

    % Construct a basis for the homogenous soln
    % Note there's 1 nullspace basis vector per free variable
    % Get qth free variable, and set such to 1, the rest 0
    nullBasis = zeros(n, numel(freeColumns));
    for q = 1:numel(freeColumns)
        freeColumn = freeColumns(q);
        nullBasis(freeColumn, q) = 1;

        % Homogenous pivot has form x_{p_r} + a_{rq} x_q = 0, so if 
        % x_q = 1, then x_{p_r} = -a_{rq} mod5
        for r = 1:pivotCount
            nullBasis(pivotColumns(r), q) = ...
                mod(-augmented(r, freeColumn), 5);
        end
    end

    feasible = true;
end

% Find independent cols spanning F_5 col space
function basis = gf5_column_basis(M)

    M = mod(M, 5);
    if isempty(M)
        basis = zeros(size(M, 1), 0);
        return
    end

    % Just push it to rref below :)
    [~, pivotColumns, ~] = gf5_rref(M);
    basis = M(:, pivotColumns);
end

% Gaussian elimination over F_5 for a homogeneous system
function [R, pivotColumns, rankValue] = gf5_rref(A)
    A      = mod(round(A), 5); % og matrix cleaned up
    [m, n] = size(A);
    R      = A;                % working copy; should be rref(A) at the end
    pivotColumns = zeros(1, min(m, n)); % should identify independent cols
    rankValue = 0;
    row       = 1;
    inverses  = [0, 1, 3, 2, 4]; % (01234)^(-1) = (01324)

    for column = 1:n

        % If every col has a pivot, no more are possible
        % So for example if 3x10, then at max there's 3 pivots
        if row > m
            break
        end

        % Search current col from pivot row -> 1st nonzero entry
        pivotOffset = find(R(row:m, column) ~= 0, 1, 'first');

        % If there's no pivot, next col
        if isempty(pivotOffset)
            continue
        end

        % E.g. if row = 3, pivotOffset = 2, then pivot in row 3 + 2 - 1 = 4
        pivotRow = row + pivotOffset - 1;

        % If there's pivot, then swap rows
        if pivotRow ~= row
            R([row, pivotRow], :) = R([pivotRow, row], :);
        end

        % Scale row on top (pivotRow) to 1
        pivotValue = R(row, column);
        R(row, :) = mod(inverses(pivotValue + 1) * R(row, :), 5);

        % Records all entire pivot row
        factors      = R(:, column);
        factors(row) = 0; % Shouldn't pivot itself

        % Actual step in subtracting off scaled row
        R = mod(R - factors * R(row, :), 5);

        % With pivot, increase the rank, record col, and move to next row
        rankValue               = rankValue + 1;
        pivotColumns(rankValue) = column;
        row                     = row + 1;
    end

    pivotColumns = pivotColumns(1:rankValue);
end

% Recall for odd: (lambda'_i, lambda'_j), 
% and even: (c, a'_i, a'_j, c'_i, c'_j)
% 
% They all need to be nonzero for Lemma 12, which are part of x_{even/odd}
% = x_particular + Nt, thus we only select those coordiantes via
% projection by pi. So by focusing on pi(x_particular) + Im(pi(N)) in
% F_5^d, we check if there's any non-axis pts. As |F_5^2| = 25 and |F_5^5|
% = 3125, checks are relatively quick. Indices = what to snatch
function [tf, values, witness] = ...
    affine_projection_has_all_nonzero(particular, nullBasis, indices)

    % Projection onto relevant coordinates
    point = mod(particular(indices), 5);
    projectedDirections = mod(nullBasis(indices, :), 5);

    % Gaussian elimination to gather independent cols
    if isempty(projectedDirections)
        pivotColumns = [];
    else
        [~, pivotColumns, ~] = gf5_rref(projectedDirections);
    end

    projectedBasis = projectedDirections(:, pivotColumns); % independent cols in N
    fullBasis      = nullBasis(:, pivotColumns); % Contain full 102/111-d directions
    rankValue      = size(projectedBasis, 2);    % get rank Im(pi(N))
    projectionDimension = numel(indices);        % 2 if odd, 5 if even

    % Look at all possible values in F_5^{rankValue}
    values  = zeros(max(1, 5^rankValue), projectionDimension);
    count   = 0;
    tf      = false;
    witness = [];

    % If rank = 0, check if they're all nonzero to be a soln
    if rankValue == 0
        values = point(:).';
        tf = all(point ~= 0);
        if tf
            witness = particular;
        end
        return
    end

    % If rank isn't 0, make an rankValue-dimensional grid
    % E.g. if 4, then have initialize (a, b, c, d) with each entry in F_5
    coefficientCells      = cell(1, rankValue);
    [coefficientCells{:}] = ndgrid(0:4);
    coefficientMatrix     = zeros(5^rankValue, rankValue);

    for q = 1:rankValue
        coefficientMatrix(:, q) = coefficientCells{q}(:);
    end

    % For all possible coeffs, turn into col vector t
    % Then compute pi(x_0) + pi(N')t mod5
    for q = 1:size(coefficientMatrix, 1)
        count        = count + 1;
        coefficients = coefficientMatrix(q, :).';
        value        = mod(point + projectedBasis * coefficients, 5);
        values(count, :) = value(:).';

        % If SUCCEED, record incident and fail lemma
        if ~tf && all(value ~= 0)
            tf = true;
            witness = mod(particular + fullBasis * coefficients, 5);
        end
    end

    % If there's duplicate projected values, toss out
    values = unique(values(1:count, :), 'rows');
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% --------- HELPER FUNCTIONS 4: Product for residue conditions -------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Recall F is 5x5x4 as one matrix, while R is 4 matrices, each 5x5
% We later want (FR)_{outputRow, outputColumn) = sum_{k=1}^5 F_(ik)R_(kj)
% F_(ik) = f0 + f1 chi + f2 chi^2 + f3 chi^3
% R_(kj) = r0 + r1 chi + r2 chi^2 + r3 chi^3
% component = 0, 1, 2, 3 are coeffs for chi^(component)
% fullConstant = FALSE has 1st coeff done mod5, else mod25
%
% Instead of doing FR, it PREPS! to do FR by encoding row vector
% This is as we have R unknown, so we want product_row (dot) r = (FR)_ij
function row = product_row(F, outputRow, outputColumn, component, fullConstant, layout)

    row = zeros(1, layout.nR);

    for k = 1:5
        f0 = F(outputRow, k, 1);
        f1 = F(outputRow, k, 2);
        f2 = F(outputRow, k, 3);
        f3 = F(outputRow, k, 4);

        % chi^0: f0 r0 - 5(f1 r3 + f2 r2 + f3 r1) (chi^4 = -5mod chi^5)
        % So fullConstant = TRUE means compute completely
        % With R_(kj), recall r0 lies in idx0(k,j), r1 in idx1(k,j), etc.
        % Notice: because row was INITIALIZED as all 0's, just puts in F
        if component == 0 && fullConstant
            row(layout.idx0(k, outputColumn)) = ...
                row(layout.idx0(k, outputColumn)) + f0;
            row(layout.idx1(k, outputColumn)) = ...
                row(layout.idx1(k, outputColumn)) - 5 * f3;
            row(layout.idx2(k, outputColumn)) = ...
                row(layout.idx2(k, outputColumn)) - 5 * f2;
            row(layout.idx3(k, outputColumn)) = ...
                row(layout.idx3(k, outputColumn)) - 5 * f1;

        % If fullConstant = FALSE, compute mod5 = f0 r0 only
        elseif component == 0
            row(layout.idx0(k, outputColumn)) = ...
                row(layout.idx0(k, outputColumn)) + mod(f0, 5);

        % chi^1: f0 r1 + f1 r0
        elseif component == 1
            row(layout.idx1(k, outputColumn)) = ...
                row(layout.idx1(k, outputColumn)) + mod(f0, 5);
            row(layout.idx0(k, outputColumn)) = ...
                row(layout.idx0(k, outputColumn)) + f1;

        % chi^2: f0 r2 + f1 r1 + f2 r0
        elseif component == 2
            row(layout.idx2(k, outputColumn)) = ...
                row(layout.idx2(k, outputColumn)) + mod(f0, 5);
            row(layout.idx1(k, outputColumn)) = ...
                row(layout.idx1(k, outputColumn)) + f1;
            row(layout.idx0(k, outputColumn)) = ...
                row(layout.idx0(k, outputColumn)) + f2;

        % chi^3: f0 r3 + f1 r2 + f2 r1 + f3 r0
        % 
        elseif component == 3
            row(layout.idx3(k, outputColumn)) = ...
                row(layout.idx3(k, outputColumn)) + mod(f0, 5);
            row(layout.idx2(k, outputColumn)) = ...
                row(layout.idx2(k, outputColumn)) + f1;
            row(layout.idx1(k, outputColumn)) = ...
                row(layout.idx1(k, outputColumn)) + f2;
            row(layout.idx0(k, outputColumn)) = ...
                row(layout.idx0(k, outputColumn)) + f3;
        else
            error('component must be 0, 1, 2, or 3');
        end
    end
end

% Adds row*r = rhs mod5 to Ar = b mod 5 by having new row to A, rhs to b
function [A, b] = append_mod5(A, b, row, rhs)
    A(end + 1, :) = mod(row, 5);
    b(end + 1, 1) = mod(rhs, 5);
end

% Above but mod25
function [A, b] = append_mod25(A, b, row, rhs)
    A(end + 1, :) = mod(row, 25);
    b(end + 1, 1) = mod(rhs, 25);
end

% Like above but for all 103 cols in even inputs
% So 103 even inputs [A_r A_c A_b A_kappa] + rhs
function [A5, b5, cColumn, bColumn, kColumn] = append_even_input_row( ...
    A5, b5, cColumn, bColumn, kColumn, row, cCoeff, bCoeff, kCoeff, rhs)

    A5(end + 1, :) = mod(row, 5);
    b5(end + 1, 1) = mod(rhs, 5);
    cColumn(end + 1, 1) = mod(cCoeff, 5);
    bColumn(end + 1, 1) = mod(bCoeff, 5);
    kColumn(end + 1, 1) = mod(kCoeff, 5);
end

% Like above but for all 103 cols in odd ouptuts
function [A5, b5, lambdaColumn] = append_output_mod5_row( ...
    A5, b5, lambdaColumn, row, lambdaCoeff, rhs)

    A5(end + 1, :) = mod(row, 5);
    b5(end + 1, 1) = mod(rhs, 5);
    lambdaColumn(end + 1, 1) = mod(lambdaCoeff, 5);
end

% Like above but for all 106 cols in even ouputs
function [A5, b5, aColumn, cColumn, bColumn, kColumn] = ...
    append_even_output_mod5_row(A5, b5, aColumn, cColumn, bColumn, kColumn, ...
                                row, aCoeff, cCoeff, bCoeff, kCoeff, rhs)

    A5(end + 1, :) = mod(row, 5);
    b5(end + 1, 1) = mod(rhs, 5);
    aColumn(end + 1, 1) = mod(aCoeff, 5);
    cColumn(end + 1, 1) = mod(cCoeff, 5);
    bColumn(end + 1, 1) = mod(bCoeff, 5);
    kColumn(end + 1, 1) = mod(kCoeff, 5);
end

% Repeat above but by mod25
function [A25, b25, kColumn] = append_even_output_mod25_row( ...
    A25, b25, kColumn, row, kCoeff, rhs)

    A25(end + 1, :) = mod(row, 25);
    b25(end + 1, 1) = mod(rhs, 25);
    kColumn(end + 1, 1) = mod(kCoeff, 25);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ------- HELPER FUNCTIONS 5: Matrices in M_5(Z[omega]/<chi^5>) ------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Matrix multiply A*B in Z[omega]/<chi^5>
function C = ring_mat_mul(A, B)
    C = zeros(5, 5, 4);
    for i = 1:5
        for j = 1:5
            accumulator = [0, 0, 0, 0];
            for k = 1:5
                % Dot product ith row of A with jth column of B
                % Pairwise multiply using ring_elem_mul
                product = ring_elem_mul( ...
                    squeeze(A(i, k, :)).', squeeze(B(k, j, :)).');
                accumulator(1) = mod(accumulator(1) + product(1), 25);
                accumulator(2:4) = mod(accumulator(2:4) + product(2:4), 5);
            end
            % Defines entry (ij) via [c0 c1 c2 c3]
            C(i, j, :) = accumulator;
        end
    end
end

% If a, b in Z[omega]/<chi^5>, then c = ab mod5; see Lemma 12
% a = a0 + a1 chi + a2 chi^2 + a3 chi^3, a0 in Z_25, a1, a2, a3 in F_5
function c = ring_elem_mul(a, b)

    a0 = a(1); a1 = a(2); a2 = a(3); a3 = a(4);
    b0 = b(1); b1 = b(2); b2 = b(3); b3 = b(4);

    c0 = mod(a0 * b0 - 5 * (a1 * b3 + a2 * b2 + a3 * b1), 25);
    c1 = mod(mod(a0, 5) * b1 + a1 * mod(b0, 5), 5);
    c2 = mod(mod(a0, 5) * b2 + a1 * b1 + a2 * mod(b0, 5), 5);
    c3 = mod(mod(a0, 5) * b3 + a1 * b2 + a2 * b1 + ...
             a3 * mod(b0, 5), 5);

    c = [c0, c1, c2, c3];
end

% Inputs 5x5 cyclotomic matrix A into 5 terms chi^0 -> chi^4
function R = exact_integral_to_ring5(A)

    if A.e ~= 0
        error('exact_integral_to_ring5 requires a trivial denominator.');
    end

    R = zeros(5, 5, 4);
    for i = 1:5
        for j = 1:5
            coefficient = squeeze(A.c(i, j, :)).';
            digits = elem_chi_digits(coefficient, 5); % Take x mod chi^5

            % x = d0 + d1*chi + d2*chi^2 + d3*chi^3 + d4*chi^4,
            % As d4 * chi^4 = -5d_4 mod chi^5, append to chi^0 term
            R(i, j, 1) = mod(digits(1) - 5 * digits(5), 25);
            R(i, j, 2:4) = digits(2:4);
        end
    end
end

% Like exact_integral_to_ring5 but for integer matrices
% Then clearly n = n + 0*chi + 0*chi^2 + 0*chi^3, so only change 1st entry
function R = embed_integer_matrix(A)
    R = zeros(5, 5, 4);
    R(:, :, 1) = mod(A, 25);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% -------------- HELPER FUNCTIONS 6: Make disyllables ----------------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Pseudocode: Make monosyllables, then append for disyllables
    % Also makes mathcal(B) and J from the lemmas and returns them
function [candidates, constants] = build_disyllable_candidates()

    % Mostly borrowed from Prefixes_Normal_Form() :3
    maxK = 16;
    S = gate_S();
    H = gate_H();
    T = gate_T();

    one = struct('m', {}, 'n', {}, 'A', {});
    index = 0;
    for m = 0:4
        for n = 1:4
            index = index + 1;
            one(index).m = m;
            one(index).n = n;
            one(index).A = mat_mul(mat_mul(mat_pow(S, m), H), mat_pow(T, n));
        end
    end

    candidates = struct('m1', {}, 'n1', {}, 'm2', {}, 'n2', {}, ...
                        'label', {}, 'B', {}, 'E', {});
    index = 0;

    for i = 1:numel(one)
        for j = 1:numel(one)
            index = index + 1;
            B = mat_mul(one(i).A, one(j).A);
            Bdagger = mat_dagger(B); % Take the inverse as that's our focus
            % I wanted to name it "jagger" for Maroon 5 lol

            % Sanity check as d_(chi)(B) = d_(chi)(B^{-1}) = 2 by Lemma 11
            if d_chi(B, maxK) ~= 2 || d_chi(Bdagger, maxK) ~= 2
                error('Candidate %d failed d_chi(B)=d_chi(B^{-1})=2.', index);
            end

            % Take chi^2 B^{-1} and checks if lie in M_5(Z[omega])
            Eexact = mat_mul_chi_power(Bdagger, 2);
            if Eexact.e ~= 0
                error('chi^2 B^{-1} is not in M_5(Z[omega]).');
            end

            % Outputs struct "candidate" with these fields
            candidates(index).m1 = one(i).m;
            candidates(index).n1 = one(i).n;
            candidates(index).m2 = one(j).m;
            candidates(index).n2 = one(j).n;
            candidates(index).label = sprintf( ...
                'B(%d,%d;%d,%d)', one(i).m, one(i).n, one(j).m, one(j).n);
            candidates(index).B  = B;
            candidates(index).E  = exact_integral_to_ring5(Eexact);
        end
    end

    % Take U, V, J, mathcal(B), and make them a 5x5x4 matrix
    constants.J        = ones(5);
    constants.U        = repmat((0:4).', 1, 5);
    constants.V        = repmat(0:4, 5, 1);
    constants.Bcal     = mod(constants.U + constants.V, 5);
    constants.JRing    = embed_integer_matrix(constants.J);
    constants.BcalRing = embed_integer_matrix(constants.Bcal);
end

% R mod chi^5 is stored R_ij = r0.ij + r1.ij chi + r2.ij chi^2 + r3.ij chi^3
% Thus, R stores 100 variables
function layout = variable_layout()
    layout.nR = 100;
    layout.idx0 = zeros(5); % r0.ij
    layout.idx1 = zeros(5); % r1.ij
    layout.idx2 = zeros(5); % r2.ij
    layout.idx3 = zeros(5); % r3.ij

    % Indices 1 -> 25 for r0.ij, 26 -> 50 for r1.ij, and so on
    index = 0;
    for i = 1:5
        for j = 1:5
            index = index + 1;
            layout.idx0(i, j) = index;
        end
    end
    for i = 1:5
        for j = 1:5
            index = index + 1;
            layout.idx1(i, j) = index;
        end
    end
    for i = 1:5
        for j = 1:5
            index = index + 1;
            layout.idx2(i, j) = index;
        end
    end
    for i = 1:5
        for j = 1:5
            index = index + 1;
            layout.idx3(i, j) = index;
        end
    end

    % Indices 1 -> 25 mod 25 for r0.ij, rest mod 5
    layout.rVarMods = [repmat(25, 1, 25), repmat(5, 1, 75)];

    % Need lambda'_i, lambda'_j, thus have 102 variiables in total for odd
    layout.nOdd = 102;
    layout.oddLambdaI = 101; % Not a typo :)!
    layout.oddLambdaJ = 102;

    % Inputs: c, b, kappa, with a normalized to 1
    % Outputs: c'_i, a'_i, b'_i, kappa'_i, a'_j, c'_j, b'_j, kappa'_j
    % Thus 100 + 11 = 111 variables total for even
    layout.nEven          = 111;
    layout.evenInputC     = 101;
    layout.evenInputB     = 102;
    layout.evenInputKappa = 103;
    layout.evenAI         = 104;
    layout.evenCI         = 105;
    layout.evenBI         = 106;
    layout.evenKappaI     = 107;
    layout.evenAJ         = 108;
    layout.evenCJ         = 109;
    layout.evenBJ         = 110;
    layout.evenKappaJ     = 111;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ------- HELPER FUNCTIONS 7: From Verify_Suffix_Uniqueness.m --------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% These are mostly copy and paste tbh

function G = gate_S()
    G = zero_mat(0);
    for j = 0:4
        exponent = mod(j * (j + 1) * 3, 5);
        G.c(j + 1, j + 1, :) = monomial(exponent);
    end
end

function G = gate_T()
    G = zero_mat(0);
    for j = 0:4
        exponent = mod(j^3, 5);
        G.c(j + 1, j + 1, :) = monomial(exponent);
    end
end

function G = gate_H()
    gauss = [1 0 2 2];
    G = zero_mat(1);
    for j = 0:4
        for k = 0:4
            G.c(j + 1, k + 1, :) = elem_mul(gauss, monomial(j * k));
        end
    end
end

function M = zero_mat(e)
    M.c = zeros(5, 5, 4);
    M.e = e;
end

function I = eye_mat()
    I = zero_mat(0);
    for j = 1:5
        I.c(j, j, :) = [1 0 0 0];
    end
end

function C = mat_mul(A, B)
    C = zero_mat(A.e + B.e);
    for i = 1:5
        for j = 1:5
            accumulator = [0 0 0 0];
            for k = 1:5
                accumulator = accumulator + elem_mul( ...
                    squeeze(A.c(i, k, :)).', squeeze(B.c(k, j, :)).');
            end
            C.c(i, j, :) = accumulator;
        end
    end
    C = normalize_mat(C);
end

function P = mat_pow(A, n)
    P = eye_mat();
    for q = 1:n
        P = mat_mul(P, A);
    end
end

function B = mat_mul_elem(A, q)
    B = zero_mat(A.e);
    for i = 1:5
        for j = 1:5
            B.c(i, j, :) = elem_mul(squeeze(A.c(i, j, :)).', q);
        end
    end
    B = normalize_mat(B);
end

function B = mat_mul_chi_power(A, k)
    q = [1 0 0 0];
    chi = [1 -1 0 0];
    for t = 1:k
        q = elem_mul(q, chi);
    end
    B = mat_mul_elem(A, q);
end

% [[NEW]] Take the inverse, which in SU(5) is the conjugate transpose
function A = mat_dagger(B)
    A = zero_mat(B.e);
    for i = 1:5
        for j = 1:5
            A.c(j, i, :) = elem_conjugate(squeeze(B.c(i, j, :)).');
        end
    end
    A = normalize_mat(A);
end

function k = d_chi(A, maxK)
    for t = 0:maxK
        B = mat_mul_chi_power(A, t);
        if B.e == 0
            k = t;
            return
        end
    end
    error('d_chi was not found up to maxK=%d.', maxK);
end

function A = normalize_mat(A)
    while A.e > 0 && all(mod(A.c(:), 5) == 0)
        A.c = A.c / 5;
        A.e = A.e - 1;
    end
end

function q = monomial(exponent)
    exponent = mod(exponent, 5);
    if exponent <= 3
        q = zeros(1, 4);
        q(exponent + 1) = 1;
    else
        q = [-1 -1 -1 -1];
    end
end

function c = elem_mul(a, b)
    c = [0 0 0 0];
    for i = 0:3
        for j = 0:3
            c = c + a(i + 1) * b(j + 1) * monomial(i + j);
        end
    end
end

% [[NEW]] Take conjugate of entry
% a0 + a1 omega + a2 omega^2 + a3 omega^3
% Complex conj: bar(a) = a0 + a1 omega^4 + a2 omega^3 + a3 omega^2
% = a0 + a1 (-1 - omega - omega^2 - omega^3) + a2 omega^3 + a3 omega^2
% = (a0 - a1) + (-a1) omega + (a3 - a1) omega^2 + (a2 - a1) omega^3
% +1 index as MATLAB starts indices at 1
function c = elem_conjugate(a)
    c = [a(1) - a(2), -a(2), a(4) - a(2), a(3) - a(2)];
end

% [[NEW]] For a = Z[omega], define a = a0 + a1 chi + a2 chi^2 + ....
% So to get a mod chi^r, have d = P(a), have chi | a - d
% Then divide by (a - d)/chi and repeat
function digits = elem_chi_digits(a, r)
    digits = zeros(1, r);
    q = a;

    for t = 1:r
        % d = P(q) = coeff sum mod 5
        d = mod(sum(q), 5);
        digits(t) = d;
        
        % Have q <- (q - q0)/chi
        q_minus_d = q;
        q_minus_d(1) = q_minus_d(1) - d;

        [q, ok] = elem_div_chi_once(q_minus_d);

        if ~ok
            error('elem_chi_digits: q - digit not divisible by chi, which should not happen.')
        end
    end
end

function [b, ok] = elem_div_chi_once(c)
    s = sum(c);
    if mod(s, 5) ~= 0
        b = [0 0 0 0];
        ok = false;
        return
    end

    b3 = s / 5;
    b0 = c(1) - b3;
    b1 = c(2) + c(1) - 2 * b3;
    b2 = c(3) + c(2) + c(1) - 3 * b3;

    b = [b0 b1 b2 b3];
    ok = true;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ----------------- HELPER FUNCTIONS 8: Miscellaneous ----------------- %%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Take all input arguments
function opts = parse_options(varargin)
    parser = inputParser;
    parser.FunctionName = 'Verify_Disyllable_Separation';

    % Args left to right: 1st is input, 2nd is str detector
    % 3rd is IF specific str IS NOT detected, THEN default to 'both', Inf, etc.
    % 4th is IF specific str IS detected, THEN ensure input is correct class
    addParameter(parser, 'Parity', 'both', @(x) ischar(x) || isstring(x));
    addParameter(parser, 'MaxPairs', Inf, @(x) isnumeric(x) && isscalar(x) && x > 0);
    addParameter(parser, 'StopOnCollision', true, @(x) islogical(x) || isnumeric(x));
    addParameter(parser, 'ProgressEvery', 100, @(x) isnumeric(x) && isscalar(x) && x >= 0);
    addParameter(parser, 'PairStart', 1, @(x) isnumeric(x) && isscalar(x) && x >= 1);

    parse(parser, varargin{:});
    opts                 = parser.Results;
    opts.Parity          = lower(char(opts.Parity));
    opts.StopOnCollision = logical(opts.StopOnCollision);
    opts.MaxPairs        = floor(opts.MaxPairs);
    opts.PairStart       = floor(opts.PairStart);

    % Double single quotations is if single, interpreted to end str
    if ~ismember(opts.Parity, {'both', 'odd', 'even'})
        error('Parity must be ''both'', ''odd'', or ''even''.');
    end
end

% If there is an element in the intersection, encode that sucker
function collision = make_collision(parity, i, j, candidates, witness, values)
    collision.parity  = parity;
    collision.i       = i;
    collision.j       = j;
    collision.label_i = candidates(i).label;
    collision.label_j = candidates(j).label;
    collision.affine_particular_mod5   = witness;
    collision.projected_leading_values = values;
end

% If the lemma is false, let me know :(
function print_collision(collision)
    fprintf('\n*** %s collision found ***\n', upper(collision.parity));
    fprintf('Candidate %d: %s\n', collision.i, collision.label_i);
    fprintf('Candidate %d: %s\n', collision.j, collision.label_j);
    fprintf('Projected nonzero leading-output values:\n');
    disp(collision.projected_leading_values);
end

% Turn TRUE/FALSE into PASS/FAIL for the lemma proof
function s = pass_string(tf)
    if tf
        s = 'PASS';
    else
        s = 'FAIL';
    end
end
