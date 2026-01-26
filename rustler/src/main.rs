use clap::{Parser, Subcommand};

mod common;
pub mod fly;
pub mod fly_ablation2;
pub mod fly_ablation4;
mod pre;
mod pre10;
mod get_table_width;
mod get_node_deg;
mod get_subgraph_size;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Pre(pre::Cli),
    Pre10(pre10::Cli),
    GetTableWidth(get_table_width::Cli),
    GetNodeDeg(get_node_deg::Cli),
    GetSubgraphSize(get_subgraph_size::Cli),
    Fly(fly::Cli),
    Fly_ablation2(fly_ablation2::Cli),
    Fly_ablation4(fly_ablation4::Cli),
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Pre(cli) => {
            pre::main(cli);
        }
        Command::Pre10(cli) => {
            pre10::main(cli);
        }
        Command::GetTableWidth(cli) => {
            get_table_width::main(cli);
        }
        Command::GetNodeDeg(cli) => {
            get_node_deg::main(cli);
        }
        Command::GetSubgraphSize(cli) => {
            get_subgraph_size::main(cli);
        }
        Command::Fly(cli) => {
            fly::main(cli);
        }
        Command::Fly_ablation2(cli) => {
            fly_ablation2::main(cli);
        }
        Command::Fly_ablation4(cli) => {
            fly_ablation4::main(cli);
        }
    }
}
