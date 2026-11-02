
%% Student Engagement and Learning Model
% Simulates the effects of teacher training on student engagement
% and student skill development.

clear; clc; %close all;

%% Model Parameters (Unknown - to be calibrated)

% Engagement parameters
epsilon = 1;    % Maximum engagement
r       = 0.25;    % Engagement growth rate
lambda  = 0.2;    % Engagement decay rate
s_g     = 0.6;    % Grade-dependent student responsiveness

% Learning parameters
n       = 0.25;    % Learning rate
theta   = 1.5;    % Learning exponent

%% Teacher Training Function
age_segments = [5, 10, 15, 20, 25];
trained_percents = [1 0.75 0.8 0.25 0.2];
u = @(t) trained_percents(1)*(t >= age_segments(1) & t < age_segments(2)) + ...
         trained_percents(2)*(t >= age_segments(2) & t < age_segments(3)) + ...
         trained_percents(3)*(t >= age_segments(3) & t < age_segments(4)) + ...
         trained_percents(4)*(t >= age_segments(4) & t < age_segments(5)) + ...
         trained_percents(5)*(t >= age_segments(5));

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
ylim([0 epsilon])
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

%%
t_plot = linspace(tspan(1), tspan(2), 500);

figure;
stairs(t_plot, u(t_plot), 'LineWidth', 2);
xlabel('Time (Years)');
ylabel('Fraction of Trained Teachers');
ylim([0 1.1]);
grid on;
title('Teacher Training Schedule');