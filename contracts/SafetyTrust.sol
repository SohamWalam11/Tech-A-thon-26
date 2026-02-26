// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/access/AccessControl.sol";
import "@openzeppelin/contracts/token/ERC20/ERC20.sol";

contract SafetyTrust is ERC20, AccessControl {
    bytes32 public constant LOGGER_ROLE = keccak256("LOGGER_ROLE");
    bytes32 public constant SCORE_ROLE = keccak256("SCORE_ROLE");

    struct AuditRecord {
        bytes32 logHash;
        address worker;
        uint64 timestamp;
    }

    struct WorkerScore {
        uint16 score;
        uint32 weekNumber;
        uint64 updatedAt;
    }

    uint16 public immutable fineThreshold;
    uint16 public immutable rewardThreshold;
    uint256 public immutable rewardMintAmount;

    mapping(address => WorkerScore) public workerScores;
    mapping(address => mapping(uint32 => bool)) public rewardMintedForWeek;

    AuditRecord[] private _auditRecords;

    event AuditLogged(bytes32 indexed logHash, address indexed worker, uint64 timestamp, uint256 indexed index);
    event ScoreUpdated(address indexed worker, uint16 score, uint32 weekNumber, uint64 updatedAt);
    event FineTriggered(address indexed worker, uint16 score, uint32 weekNumber, uint256 fineUnits);
    event RewardMinted(address indexed worker, uint32 weekNumber, uint256 amount);

    error InvalidAddress();
    error InvalidTimestamp();
    error InvalidScore();
    error StaleWeekNumber(uint32 currentWeek, uint32 submittedWeek);

    constructor(
        string memory tokenName,
        string memory tokenSymbol,
        uint16 _fineThreshold,
        uint16 _rewardThreshold,
        uint256 _rewardMintAmount,
        address admin,
        address logger,
        address scorer
    ) ERC20(tokenName, tokenSymbol) {
        if (admin == address(0) || logger == address(0) || scorer == address(0)) revert InvalidAddress();
        if (_fineThreshold > 100 || _rewardThreshold > 100) revert InvalidScore();

        fineThreshold = _fineThreshold;
        rewardThreshold = _rewardThreshold;
        rewardMintAmount = _rewardMintAmount;

        _grantRole(DEFAULT_ADMIN_ROLE, admin);
        _grantRole(LOGGER_ROLE, logger);
        _grantRole(SCORE_ROLE, scorer);
    }

    function logViolation(bytes calldata violationPayload, address worker, uint64 timestamp)
        external
        onlyRole(LOGGER_ROLE)
        returns (bytes32)
    {
        if (worker == address(0)) revert InvalidAddress();
        if (timestamp == 0) revert InvalidTimestamp();

        bytes32 payloadHash = sha256(violationPayload);

        _auditRecords.push(AuditRecord({logHash: payloadHash, worker: worker, timestamp: timestamp}));

        uint256 index = _auditRecords.length - 1;
        emit AuditLogged(payloadHash, worker, timestamp, index);
        return payloadHash;
    }

    function updateWeeklyScore(address worker, uint16 score, uint32 weekNumber) external onlyRole(SCORE_ROLE) {
        if (worker == address(0)) revert InvalidAddress();
        if (score > 100) revert InvalidScore();

        WorkerScore memory previous = workerScores[worker];
        if (weekNumber < previous.weekNumber) {
            revert StaleWeekNumber(previous.weekNumber, weekNumber);
        }

        uint64 nowTs = uint64(block.timestamp);
        workerScores[worker] = WorkerScore({score: score, weekNumber: weekNumber, updatedAt: nowTs});

        emit ScoreUpdated(worker, score, weekNumber, nowTs);

        if (score < fineThreshold) {
            emit FineTriggered(worker, score, weekNumber, _computeFineUnits(score));
        }

        if (score > rewardThreshold && !rewardMintedForWeek[worker][weekNumber]) {
            rewardMintedForWeek[worker][weekNumber] = true;
            _mint(worker, rewardMintAmount);
            emit RewardMinted(worker, weekNumber, rewardMintAmount);
        }
    }

    function getAuditRecord(uint256 index) external view returns (AuditRecord memory) {
        return _auditRecords[index];
    }

    function getAuditRecordCount() external view returns (uint256) {
        return _auditRecords.length;
    }

    function _computeFineUnits(uint16 score) internal pure returns (uint256) {
        unchecked {
            return uint256(100 - score) * 1e18;
        }
    }
}
