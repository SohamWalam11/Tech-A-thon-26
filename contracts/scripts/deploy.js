const hre = require("hardhat");

function requiredEnv(name) {
  const value = process.env[name];
  if (!value || value.trim().length === 0) {
    throw new Error(`Missing required env: ${name}`);
  }
  return value;
}

async function main() {
  const [deployer] = await hre.ethers.getSigners();
  if (!deployer) {
    throw new Error("No deployer account available. Check DEPLOYER_PRIVATE_KEY.");
  }

  const tokenName = process.env.TOKEN_NAME || "SafetyToken";
  const tokenSymbol = process.env.TOKEN_SYMBOL || "SAFE";
  const fineThreshold = Number(process.env.FINE_THRESHOLD || 50);
  const rewardThreshold = Number(process.env.REWARD_THRESHOLD || 95);
  const rewardMintAmount = BigInt(process.env.REWARD_MINT_AMOUNT || "1000000000000000000");

  if (Number.isNaN(fineThreshold) || fineThreshold < 0 || fineThreshold > 100) {
    throw new Error("Invalid FINE_THRESHOLD");
  }
  if (Number.isNaN(rewardThreshold) || rewardThreshold < 0 || rewardThreshold > 100) {
    throw new Error("Invalid REWARD_THRESHOLD");
  }

  const admin = requiredEnv("ADMIN_ADDRESS");
  const logger = requiredEnv("LOGGER_ADDRESS");
  const scorer = requiredEnv("SCORE_ADDRESS");

  const factory = await hre.ethers.getContractFactory("SafetyTrust");
  const contract = await factory.deploy(
    tokenName,
    tokenSymbol,
    fineThreshold,
    rewardThreshold,
    rewardMintAmount,
    admin,
    logger,
    scorer
  );

  await contract.waitForDeployment();
  const address = await contract.getAddress();

  console.log("Network:", hre.network.name);
  console.log("Deployer:", deployer.address);
  console.log("SafetyTrust:", address);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
