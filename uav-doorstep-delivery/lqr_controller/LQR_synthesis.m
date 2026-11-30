%% 1. AUTHENTIC DRONE PARAMETERS
m = 1.516; % Authentic Mass (kg)
g = 9.81;
Ixx = 0.018439291; Iyy = 0.022151857; Izz = 0.02879306; % Authentic Inertia
b = 1.24e-5;     %Authentic Lift
d = 2.22e-7;    %Authentic Drag
l = 0.225;

%% 1. Initialize State-Space Matrices
A = zeros(12,12);
% States: [x y z phi theta psi vx vy vz p q r]
A(1:6, 7:12) = eye(6); % Kinematics (Position/Angle derivative = Velocity/Rate)
A(7,5) = g;            % Tilt-to-accel (Pitch affects X acceleration)
A(8,4) = -g;           % Tilt-to-accel (Roll affects Y acceleration)

B = zeros(12,4);
B(9,1) = 1/m;          % Vertical Thrust -> Z acceleration
B(10,2) = 1/Ixx;       % Roll Torque -> p acceleration
B(11,3) = 1/Iyy;       % Pitch Torque -> q acceleration
B(12,4) = 1/Izz;       % Yaw Torque -> r acceleration

C = eye(12);
D = zeros(12,4);

C_6 = [eye(6), zeros(6,6)];   % 6×12: selects x,y,z,phi,theta,psi
D_6 = zeros(6,4)

%% 2. PHYSICAL TUNING (The "R-Scaling" Strategy)
% Instead of tiny decimals, we use realistic "allowable" deviations.
% This prevents the controller from overreacting to noise.

max_pos_err   = 0.1; % Allow 0.5m error before "panic"
max_pos_err_z = 0.1; 
max_ang_err   = deg2rad(10); % Allow 10 degrees error
max_vel_err   = 0.3; % Allow 1m/s velocity
max_rate_err  = 0.3; % Allow 0.5 rad/s rotation rate


% Penalties (Q)
qx = 1/(max_pos_err^2);
qz = 1/(max_pos_err_z^2);
qa = 1/(max_ang_err^2);
qv = 1/(max_vel_err^2);
qr = 1/(max_rate_err^2);

Q = diag([qx, qx, qz, qa, qa, qa, qv, qv, qv, qr, qr, qr]);

% --- THE KEY FIX: Increase R ---
% In your AHP, Safety (Saturation) was 0.28.
% Increasing R penalizes high motor commands.
% A value of 10-100 is usually the "sweet spot" for Simscape/DJI 2212.

R = diag([1500, 1500, 1500, 15000]);
I_mat = diag([1, 1, 1])
% Calculate Gain
[K, S, P] = lqr(A, B, Q, R);

%% 3. N-bar (Reference Scaling)
C_track = zeros(4,12);
C_track(1,1)=1; C_track(2,2)=1; C_track(3,3)=1; C_track(4,6)=1; % [x y z psi]
Nbar = -inv(C_track * inv(A - B*K) * B);
Nbar(:, 3) = Nbar(:, 3) * 1%3.5;
disp('--- Tuning Results ---');
fprintf('Max Gain Value: %.2f (Should be < 100 for stability)\n', max(abs(K(:))));

%Motor_mixer = [b b b b; 0 -l*b 0 l*b; -l*b 0 l*b 0; d -d d -d]

Motor_mixer = [ b,      b,      b,      b;      % Total Thrust (U1)
    -l*b,    l*b,    l*b,   -l*b;    % Roll Moment  (U2)
      l*b,   -l*b,    l*b,   -l*b;    % Pitch Moment (U3)
      -d,      -d,     d,     d];     % Yaw Moment   (U4)

Motor_mixer_inverse = inv(Motor_mixer);

% Calculate Hover RPM (to verify)
U_hover = [m*g; 0; 0; 0];
w_hover_sq = Motor_mixer_inverse * U_hover;
w_hover = sqrt(w_hover_sq(4)); 