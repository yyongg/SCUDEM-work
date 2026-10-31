
%% Student Engagement and Learning Model
% Simulates the effects of teacher training on student engagement
% and student skill development.

clear; clc; close all;

%% Model Parameters (Unknown - to be calibrated)

% Engagement parameters
epsilon = 1;    % Maximum engagement
r       = 0.5;    % Engagement growth rate
lambda  = 0.3;    % Engagement decay rate
s_g     = 0.6;    % Grade-dependent student responsiveness

% Learning parameters
n       = 0.5;    % Learning rate
theta   = 1.5;    % Learning exponent

% Teacher training
u = @(t) 0.5;     % Fraction of teachers trained at time t [0,1]

%% Initial Conditions

E0 = 0;         % Initial engagement
P0 = 0.1;       % Initial skill with trained teachers
B0 = 0.1;       % Initial baseline skill

y0 = [E0; P0; B0];

%% Simulation Time

tspan = [5 25]; % Years

%% Differential Equations

model = @(t,y) [
    % 1. Student engagement
    r * u(t) * s_g * (epsilon - y(1)) - lambda * y(1);

    % 2. Student skill with trained teachers
    n * (1 + y(1)) * y(2)^theta * (1 - y(2));

    % 3. Baseline student skill (no trained teachers)
    n * y(3)^theta * (1 - y(3))
];

%% Solve Differential Equations

[t,y] = ode45(model, tspan, y0);

% Extract state variables
E = y(:,1);
P = y(:,2);
B = y(:,3);

%% Plot Results

figure;

subplot(3,1,1)
plot(t,E,'LineWidth',2);
ylabel('Engagement (E)');
title('Student Engagement and Learning Model');
grid on;

subplot(3,1,2)
plot(t,P,'b','LineWidth',2);
hold on;
plot(t,B,'r--','LineWidth',2);
ylabel('Student Skill');
legend('Trained Teachers','Baseline');
grid on;

subplot(3,1,3)
plot(t,P-B,'k','LineWidth',2);
xlabel('Time (Years)');
ylabel('Skill Difference');
title('Impact of Teacher Training');
grid on;
