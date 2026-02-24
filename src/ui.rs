use bevy::prelude::*;
use crate::components::*;

pub fn spawn_hud(commands: &mut Commands) {
    commands.spawn((
        Text::new("Score: 0"),
        TextFont {
            font_size: 24.0,
            ..default()
        },
        TextColor(Color::linear_rgb(0.2, 0.2, 1.0)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(10.0),
            left: Val::Px(10.0),
            ..default()
        },
        ScoreText,
    ));
    commands.spawn((
        Text::new("Enemy Score: 0"),
        TextFont {
            font_size: 24.0,
            ..default()
        },
        TextColor(Color::linear_rgb(1.0, 0.0, 0.0)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(30.0),
            left: Val::Px(10.0),
            ..default()
        },
        TotalEnemyScoreText,
    ));

    commands.spawn((
        Text::new("Lives: 5"),
        TextFont {
            font_size: 24.0,
            ..default()
        },
        TextColor(Color::linear_rgb(0.2, 0.2, 1.0)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(10.0),
            right: Val::Px(10.0),
            ..default()
        },
        LivesText,
    ));
}

pub fn update_score_ui(score: Res<Score>, mut query: Query<&mut Text, With<ScoreText>>) {
    if score.is_changed() {
        for mut text in &mut query {
            **text = format!("Score: {}", score.0);
        }
    }
}

pub fn update_escore_ui(score: Res<TotalEnemyScore>, mut query: Query<&mut Text, With<TotalEnemyScoreText>>) {
    if score.is_changed() {
        for mut text in &mut query {
            **text = format!("Enemy Score: {}", score.0);
        }
    }
}

pub fn update_lives_ui(lives: Res<Lives>, mut query: Query<&mut Text, With<LivesText>>) {
    if lives.is_changed() {
        for mut text in &mut query {
            **text = format!("Lives: {}", lives.0);
        }
    }
}

pub fn on_game_over(mut commands: Commands, score: Res<Score>) {
    commands.spawn((
        Text::new(format!("GAME OVER\nScore: {}\nPress R to restart", score.0)),
        TextFont {
            font_size: 48.0,
            ..default()
        },
        TextColor(Color::srgb(1.0, 0.3, 0.3)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Percent(35.0),
            left: Val::Percent(25.0),
            ..default()
        },
        GameOverText,
    ));
}
